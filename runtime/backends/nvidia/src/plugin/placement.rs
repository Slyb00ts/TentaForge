// =============================================================================
// File: placement.rs
// Description: ADR-0039 group 18 for the NVIDIA engine: what the card and the engine cost, answered before
//              anything is loaded. Descriptive only: no word reserves memory or grants a placement.
// Example: placement::kv_block_bytes(&shape, ENCODING_FP16, ENCODING_FP16, codes_built)?
// =============================================================================

//! The engine (`crate::engine`) pages its key and value pool in blocks of 16 positions, 2 bytes a value (f16), for
//! the full-attention layers only; a seat's recurrent state and convolution window live beside it; the step
//! buffers are sized for the most rows one call carries. Every figure below is computed from the same
//! [`EngineShape`] the engine allocates from, so the report cannot disagree with the allocation.

use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineLimits, EngineShape, PASS_LOGIT_ROWS, honoured_verify_lanes,
    host_embedding_requested,
};
use crate::plugin::card::CardFacts;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_cache::one_budget::PoolMode;
use tenta_device::plugin::repr::{
    CacheEncodingRowRepr, KvBlockBytesRepr, ModelShapeRepr, PlacementCapabilitiesRepr,
    WorkingSetRepr,
};

/// Positions one prompt pass covers (the prefill chunk a workspace policy may name): the host's chunk, a whole
/// number of blocks.
pub(crate) const NVIDIA_PROMPT_PASS: u64 = 256;
const _: () = assert!(NVIDIA_PROMPT_PASS.is_multiple_of(CUDA_POOL_BLOCK_POSITIONS as u64));
/// **The longest prompt pass of every engine but NemoChonk Nano's** ([`LONGEST_PASS_OF_ANY_ENGINE`]): a host that
/// cuts its prompts in chunks of a multiple of [`NVIDIA_PROMPT_PASS`] up to it runs each in one pass, with the same bits
/// as in passes of 256 rows (a row's products, recurrence and attention are those of its seat's tokens whatever the
/// pass holds). A tensor group's wider pass reads every rank's weights once a pass: 2,048 prompt tokens on four 3090s
/// 2,640 tok/s in passes of 256, 2,919 in 512, 3,042 in 1,024 (`prefill_profile`).
pub const NVIDIA_LONGEST_PROMPT_PASS: u64 = 1024;

/// **The blocks one extent of a pool under one byte budget holds**, for blocks of `block_bytes` a row half over a granule of
/// `granule` bytes: the engine reserves and backs its pools in these whole extents (`pool_device::pool_extent`), so a
/// pool's backed blocks are a whole number of them and the blocks past the last whole extent `P` holds are never mapped.
/// The host rounds the smallest pool of a model laid out by lanes up to it, the same function on both sides (Gemma 4's
/// 31B at 34,816 positions: 1,630 blocks in `P`, 1,536 backed). One for a block of no bytes.
#[must_use]
pub fn pool_extent_blocks(block_bytes: u64, granule: u64) -> u64 {
    match (usize::try_from(block_bytes), usize::try_from(granule)) {
        (Ok(block @ 1..), Ok(granule)) => crate::engine::pool_device::pool_extent(block, granule)
            .1
            .max(1) as u64,
        _ => 1,
    }
}
const _: () = assert!(NVIDIA_LONGEST_PROMPT_PASS.is_multiple_of(NVIDIA_PROMPT_PASS));

/// **The longest prompt pass of any engine of the backend**, which the placement report names: NemoChonk Nano's block. A load
/// of another model whose chunk is longer than [`NVIDIA_LONGEST_PROMPT_PASS`] is refused by name.
pub(crate) const LONGEST_PASS_OF_ANY_ENGINE: u64 = crate::plugin::NANO_BLOCK_ROWS as u64;
const _: () = assert!(LONGEST_PASS_OF_ANY_ENGINE.is_multiple_of(NVIDIA_PROMPT_PASS));
const _: () = assert!(LONGEST_PASS_OF_ANY_ENGINE >= NVIDIA_LONGEST_PROMPT_PASS);

/// Whether a prompt pass of `rows` is one that an engine runs: a whole number of [`NVIDIA_PROMPT_PASS`] up to
/// [`LONGEST_PASS_OF_ANY_ENGINE`].
pub(crate) const fn runs_prompt_pass(rows: u64) -> bool {
    rows > 0 && rows.is_multiple_of(NVIDIA_PROMPT_PASS) && rows <= LONGEST_PASS_OF_ANY_ENGINE
}
/// **The grid a program's prompt may be cut on with the same bits**, zero where it states none: Gemma 4's program
/// [`NVIDIA_PROMPT_PASS`] (its rows are the same bits however its prompt is cut and wherever a row lies in its pass,
/// `gemma4_step`'s pass tests), every other program none. The seat capacity's `minimum_prefill_chunk` and the
/// effective plan's reuse grid (`prompt-pass`'s `parameters[1]`).
pub const fn prompt_cut_grid(gemma4: bool) -> u64 {
    if gemma4 { NVIDIA_PROMPT_PASS } else { 0 }
}
/// The rows of a packed prompt pass (ABI 30 group 31): chunks of several seats share one read of every layer's
/// weights, which a lone 256-row chunk is bound by.
pub(crate) const PACKED_PROMPT_ROWS: u64 = 1024;
/// The narrowest packed pass: a lone prefill chunk's rows.
const PACKED_PROMPT_ROWS_FLOOR: u64 = 256;
/// **The seats one packed prompt call of Muse Glimmer's dense program carries on one card** (TF-P02-141, ABI 30 group 31):
/// a chunk of each of eight seats, [`MUSE_GLIMMER_CALL_ROWS`] rows. Eight clients seated at once each write their prompt in
/// the same calls and answer their first tokens together, so they decode together as llama.cpp's eight slots do; with one
/// chunk a call the prompts were written one after another beside the earlier seats' decode, which stretched those seats'
/// decode (the median client 13.0 against llama.cpp's 14.4 t/s, `evidence/TF-P02-141/gb10-glimmer-cells-20261219.md`).
pub(crate) const MUSE_GLIMMER_CALL_SEATS: u64 = 8;
/// **The rows of a Muse Glimmer packed call**: [`MUSE_GLIMMER_CALL_SEATS`] prompt chunks of [`NVIDIA_PROMPT_PASS`]. The
/// program's pass buffers stay at [`packed_prompt_rows`] (1,024 rows on the GB10, the 420 MB pass scratch the start
/// prices), so the device runs such a call as passes of four seats' chunks (`ServedModel::prefill_greedy_rows` groups a
/// call's equal chunks by the pass's rows), each chunk's bits its own alone; no buffer grows for the call.
pub(crate) const MUSE_GLIMMER_CALL_ROWS: u64 = MUSE_GLIMMER_CALL_SEATS * NVIDIA_PROMPT_PASS;

/// **Whether `shape` is Muse Glimmer's text shape** (profile kind 18, its layered block present): the one dense program
/// whose prompt calls pack ([`prefill_call_rows`]), though its seats rewind.
#[must_use]
pub fn packs_rewinding_prompts(shape: &ModelShapeRepr) -> bool {
    matches!(
        tenta_pool_runtime::layered_of(shape),
        Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { .. }))
    )
}

/// The rows of a Muse Glimmer packed call on a known card, one card only (zero: one chunk a call): the program runs no
/// packed call over a tensor group.
fn muse_glimmer_call_rows(card_total: Option<u64>, ranks: u64) -> u64 {
    if card_total.is_some() && ranks == 1 {
        MUSE_GLIMMER_CALL_ROWS
    } else {
        0
    }
}
/// **The decode rows a Gemma 4 program's pass holds past a whole prompt chunk** (ADR-0062's riders: a mixed pass carries a
/// chunk of the prompt grid and the decode rows of the seats beside it, `DenseEngine::step_runs`): the host's mixed rounds
/// need room for at least 32 riders beside a chunk (`tenta`'s `MIXED_RIDERS_MIN`), and 64 hold every seat of an
/// eight-client burst with room. On one card only: a tensor group's program runs no mixed pass.
pub const GEMMA4_RIDER_ROWS: u64 = 64;

/// [`GEMMA4_RIDER_ROWS`] for a program that runs a mixed pass (`mixes`, [`dense_mixed_pass`]: Gemma 4 with no per-layer
/// inputs) on `ranks` cards, zero for any other program (E2B, E4B) and any group: one rule for the build, the price and the
/// host.
#[must_use]
pub const fn gemma4_rider_rows(mixes: bool, ranks: u64) -> u64 {
    if mixes && ranks == 1 {
        GEMMA4_RIDER_ROWS
    } else {
        0
    }
}

/// [`gemma4_rider_rows`] of a model of `shape`: its riders where its program runs a mixed pass.
#[must_use]
pub fn rider_rows(shape: &ModelShapeRepr, ranks: u64) -> u64 {
    gemma4_rider_rows(dense_mixed_pass(shape), ranks)
}

/// **Whether the dense engine runs a mixed pass for a model of `shape`** (`DenseEngine::packs_prompt_runs`): a Gemma 4
/// text model with no per-layer inputs (the 12B, the 31B); E2B, E4B and every other dense program run none.
#[must_use]
pub fn dense_mixed_pass(shape: &ModelShapeRepr) -> bool {
    matches!(
        tenta_pool_runtime::layered_of(shape).and_then(tenta_pool_runtime::gemma4_or_refused),
        Ok(Some((_, block))) if block.per_layer_input == 0
    )
}

/// `limits` with `riders` rows past its widest pass ([`gemma4_rider_rows`]).
#[must_use]
pub(crate) fn with_riders(limits: &EngineLimits, riders: u64) -> EngineLimits {
    EngineLimits {
        max_rows: limits.max_rows + riders as usize,
        ..*limits
    }
}
/// A dense engine's packed pass is narrowed while the working set it adds over the floor's is more than this
/// fraction of the card's memory.
const PACKED_ROWS_CARD_FRACTION: u64 = 8;

/// The pass of a hybrid engine on a card with room (the GB10): a chunk of 256 rows and the decode rows that ride it.
/// It is a floor under the host's chunk (the plan's `prompt-pass`): [`engine_limits_rows`] takes the widest of the
/// seats, the chunk and the packed rows, so a host that cuts 1,024-row chunks gets a 1,024-row pass on such a card
/// (and the engine's in-pass snapshot staging), and one that cuts 256 gets 512 as before.
const HYBRID_WIDE_ROWS: u64 = 512;

/// **One architecture's wide prompt pass**: chunks of several seats packed into one `prefill_rows` call and one pass of
/// `rows`, taken by a hybrid engine whose shape adds at most `1 / card_fraction` of the card's memory to its working set
/// at that width (a pure function of the shape and the card's memory, never of seats, batch or caller). The one line to
/// change is the table's entry. In a tensor group the figure is one rank's added bytes (its share of the buffers, its attention
/// workspace and its exchange) held to `1 / group_card_fraction`. **The 1/32 is the author's own choice, not an owner decision**
/// (a rank holds a share of the weights, so the same bytes cost it fewer slots; 1/64 would refuse 400 MB by 1 %): the 27B adds 986 MB to one card at 1,024 rows, 627 MB to a rank
/// of two and 400 MB to a rank of four.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WidePass {
    compute_capability: (u32, u32),
    rows: u64,
    card_fraction: u64,
    /// The fraction a rank of a tensor group may add: a rank holds a share of the weights, so the same bytes cost it fewer slots.
    group_card_fraction: u64,
    /// **The rows one packed call of the Stream engine carries on one card** (`qwen4-exp`, zero none): the call's chunks
    /// run in the engine's own passes (a chunk wider than its floor passes alone, as one wide pass where the pool lends its
    /// scratch, staged where its history lies in the store), so the call adds nothing to the working set and its blocks are `P`'s with the store below; packing only
    /// lets the host carry every waiting prompt forward in one call instead of one prompt to its end at a time.
    stream_call_rows: u64,
}

impl WidePass {
    fn fraction(&self, ranks: u64) -> u64 {
        if ranks > 1 {
            self.group_card_fraction
        } else {
            self.card_fraction
        }
    }
}

/// The architectures whose hybrid engines take a wide pass. sm_86 (the RTX 3090): measured with Qwen3.5 0.8B, 8 and 32
/// simultaneous requests, prefill +23.7 % and +4.7 %, decode +7.1 % and +2.8 %, p99 first-token time lower
/// (`evidence/TF-P02-104/scale-32-clients-sm86-20261106.md`). The one sixty-fourth of the card (about 395 MB on a 24 GiB card)
/// admits the 0.8B (213 MB more working set) and holds the 4B (486 MB: 8 clients prefill +8.6 %, first-token p50 +27 %; 32 clients
/// prefill -2.9 %, p50 +17 %, two rounds) and the 27B (986 MB) at the floor. The GB10 (sm_121a) has no entry: its measured packed calls raised the
/// median time to first token from 11.3 to 14.1 s (`evidence/TF-P02-105/spark-baselines.md`).
///
/// sm_86's Stream engine row (Qwen4-35B-A3B Q4_K_M on one 3090 beside its host store, `evidence/TF-P02-140/`, HTTP, 256
/// tokens): packed calls of 1,024 rows seat eight own 8K clients at once at 109.2 tokens a second in aggregate (one chunk a
/// call: four at once, 69.1) and eight own 2K clients at 310.9 (209.9); a lone prompt's time to first token is unchanged
/// (2K, 8K and 32K alternated with one chunk a call: 0.440 to 0.460 against 0.439 to 0.452 s, 1.951 to 1.967 against 1.945
/// to 1.957 s, 8.528 to 8.529 against 8.519 to 8.531 s).
const WIDE_PASSES: &[WidePass] = &[WidePass {
    compute_capability: (8, 6),
    rows: 1024,
    card_fraction: 64,
    group_card_fraction: 32,
    stream_call_rows: 1024,
}];

fn wide_pass_of(compute_capability: Option<(u32, u32)>) -> Option<&'static WidePass> {
    WIDE_PASSES
        .iter()
        .find(|entry| Some(entry.compute_capability) == compute_capability)
}

/// The widest pass any model takes on a card of `compute_capability` (zero: none), the bound a drafter's buffers are sized for
/// before the model is known.
#[must_use]
pub fn wide_pass_ceiling(compute_capability: Option<(u32, u32)>) -> u64 {
    wide_pass_of(compute_capability).map_or(0, |entry| entry.rows)
}

/// The bytes one rank of a tensor group of `ranks` allocates outside its weights and pool for `limits`: its widest
/// rank's step buffers and the key-split prompt attention's workspace where the rank allocates it
/// ([`EngineShape::split_workspace_held`]: none for a rank that holds the one-row attention), both at the load's limits
/// (its table row one block past the window), and the exchange (the figures `get_tensor_placement` answers). `None`
/// when the group cannot be cut.
pub(crate) fn tensor_rank_working_bytes(
    whole: &EngineShape,
    ranks: usize,
    limits: &EngineLimits,
) -> Option<u64> {
    let loaded = EngineLimits {
        max_blocks: limits.max_blocks + 1,
        ..*limits
    };
    let shapes = crate::tp::rank_shapes(whole, ranks).ok()?;
    let widest = shapes
        .iter()
        .map(|rank| rank.working_bytes(&loaded) + rank.split_workspace_held(&loaded) as u64)
        .max()?;
    Some(widest.saturating_add(crate::tp::exchange_bytes(whole, limits, ranks)))
}

/// The working set a hybrid engine adds at `entry.rows` over the floor's rows, from the shape alone (one seat, 2,048
/// positions): the figure [`wide_pass_rows`] holds to the card's `1 / card_fraction`. In a tensor group of `ranks` (more
/// than one) it is the added bytes of one rank (its share of the buffers, its key-split attention workspace where it
/// allocates one, and its exchange), which is the card each rank must fit.
fn wide_pass_added_bytes(engine: &EngineShape, entry: &WidePass, ranks: u64) -> Option<u64> {
    let at = |rows: u64| {
        let limits = engine_limits_rows(1, 2048, NVIDIA_PROMPT_PASS, rows, None).ok()?;
        if ranks > 1 {
            tensor_rank_working_bytes(engine, usize::try_from(ranks).ok()?, &limits)
        } else {
            Some(engine.working_bytes_in(&limits, 4))
        }
    };
    Some(at(entry.rows)?.saturating_sub(at(PACKED_PROMPT_ROWS_FLOOR)?))
}

/// The wide pass a hybrid engine takes on a card of `card_total` bytes and `compute_capability`, zero for none (a dense
/// engine, an architecture with no entry, an unknown card, or a shape adding more than the card's fraction).
fn wide_pass_rows(
    engine: &EngineShape,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    let (Some(entry), Some(total)) = (wide_pass_of(compute_capability), card_total) else {
        return 0;
    };
    if engine.is_dense() {
        return 0;
    }
    match wide_pass_added_bytes(engine, entry, ranks) {
        Some(added) if added <= total / entry.fraction(ranks) => entry.rows,
        _ => 0,
    }
}

/// **The rows one batched prefill call carries for a model of `shape`** on a card of `card_total` bytes and
/// `compute_capability`: Muse Glimmer's on one card [`MUSE_GLIMMER_CALL_ROWS`] on every architecture, a Stream engine's on
/// one card its architecture's [`WidePass::stream_call_rows`], the wide pass of a hybrid shape that fits it, zero (one
/// chunk a call) otherwise.
#[must_use]
pub fn prefill_call_rows(
    shape: &ModelShapeRepr,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    if crate::plugin::nano::is_nano(shape) {
        return crate::plugin::NANO_BLOCK_ROWS as u64;
    }
    if packs_rewinding_prompts(shape) {
        return muse_glimmer_call_rows(card_total, ranks);
    }
    if shape.stream.stream_present != 0 {
        return stream_call_rows(card_total, compute_capability, ranks);
    }
    engine_shape(shape).map_or(0, |engine| {
        wide_pass_rows(&engine, card_total, compute_capability, ranks)
    })
}

/// The rows of a Stream engine's packed call on a known card of `compute_capability`, one card only (zero: one chunk a
/// call): the engine runs no group of ranks.
fn stream_call_rows(
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    match (wide_pass_of(compute_capability), card_total) {
        (Some(entry), Some(_)) if ranks == 1 => entry.stream_call_rows,
        _ => 0,
    }
}

/// **The rule that chose the call width, for the start line** (`pass_rule=`): which table entry, the working set the
/// shape adds at its rows and the card's budget, or why there is none.
#[must_use]
pub fn prefill_call_rule(
    shape: &ModelShapeRepr,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> String {
    if crate::plugin::nano::is_nano(shape) {
        let rows = crate::plugin::NANO_BLOCK_ROWS;
        return format!("pass_rule=nano-packed-call prefill_call_rows={rows}");
    }
    if packs_rewinding_prompts(shape) {
        let rows = muse_glimmer_call_rows(card_total, ranks);
        return format!(
            "pass_rule={} prefill_call_rows={rows} call_seats={MUSE_GLIMMER_CALL_SEATS}",
            if rows > 0 {
                "muse-glimmer-packed-call"
            } else {
                "one-chunk-a-call-muse-glimmer-group"
            }
        );
    }
    let Some(entry) = wide_pass_of(compute_capability) else {
        return "pass_rule=one-chunk-a-call-architecture".to_owned();
    };
    if shape.stream.stream_present != 0 {
        let rows = stream_call_rows(card_total, compute_capability, ranks);
        return format!(
            "pass_rule={} prefill_call_rows={rows}",
            if rows > 0 {
                "stream-packed-call"
            } else {
                "one-chunk-a-call-stream"
            }
        );
    }
    let (Ok(engine), Some(total)) = (engine_shape(shape), card_total) else {
        return "pass_rule=one-chunk-a-call-unread-shape".to_owned();
    };
    if engine.is_dense() {
        return "pass_rule=one-chunk-a-call-dense".to_owned();
    }
    let added = wide_pass_added_bytes(&engine, entry, ranks).unwrap_or(u64::MAX);
    let budget = total / entry.fraction(ranks);
    format!(
        "pass_rule={} prefill_call_rows={} added_mb={} budget_mb={} card_fraction={}",
        if added <= budget {
            "wide-pass-shape-cost"
        } else {
            "one-chunk-a-call-shape-cost"
        },
        wide_pass_rows(&engine, card_total, compute_capability, ranks),
        added / 1_000_000,
        budget / 1_000_000,
        entry.fraction(ranks)
    )
}

/// A hybrid engine takes [`HYBRID_WIDE_ROWS`] on a card of at least this size (the GB10's 128 GiB; the few hundred MiB
/// it adds would cost a 24 GiB card slots, 7 against 10). Shape-free, so the host reads the same answer.
pub const HYBRID_WIDE_MIN_CARD: u64 = 64 << 30;
/// Memory kept for the driver and the operating system on a card that shares memory with the host.
pub(crate) const DRIVER_HEADROOM: u64 = 2 << 30;
/// The memory kept back where the free figure is live (Windows: NVML, which already leaves out what the desktop and
/// other processes hold). **A WDDM process may use about 94 % of the card** (the rest is the video memory manager's
/// and the desktop's): past that the manager pages the process's allocations and the server falls to a quarter of
/// its speed. Measured on an RTX 4090 with the 27B MXFP4 model, 16 clients, speculation off, answers identical:
/// 512 MiB kept back (card full to 24.8 GB of 25.8) 59 tokens/s and a TTFT p50 of 22 s; 1.25 GiB (24.5 GB) 89
/// tokens/s; 2 GiB (23.4 GB used) **324 tokens/s** and 2.7 s; with 512 MiB and the pool cut by hand to 1.5 GiB
/// (24.2 GB used) 200 tokens/s. The earlier 512 MiB (11 slots, the card never above 23 GB) was right for the count it
/// measured and wrong once the count grew with the lanes cut (`evidence/TF-P02-104/README.md`).
#[cfg(windows)]
const DRIVER_HEADROOM_LIVE: u64 = 2048 << 20;
/// **Linux's row**: `cuMemGetInfo` counts every allocation of every process and no video memory manager pages a
/// process's memory, so only what the driver takes lazily past the load is kept back. Measured on an RTX 3090 (sm_86)
/// with Qwen4-35B-A3B under `--vram 99%`, its pool and wide pass scratch full
/// (`evidence/TF-P02-140/nvidia-qwen4-one-3090-fit-20261212.md`).
#[cfg(not(windows))]
const DRIVER_HEADROOM_LIVE: u64 = 256 << 20;
/// The page a device allocation is charged in, and the alignment of every seam.
const GRANULE: u64 = 4096;

/// **What the card has free now**: on Windows NVML's figure (under WDDM the driver's own does not see what the desktop
/// and other applications hold), elsewhere the driver's `cuMemGetInfo` read with the facts (every process's
/// allocations counted); `None` for facts read without an opened card, so the report keeps the card's total.
#[cfg(windows)]
fn live_free(facts: &CardFacts) -> Option<u64> {
    crate::driver::nvml_free_memory(facts.pci_domain, facts.pci_bus, facts.pci_device)
}

#[cfg(not(windows))]
fn live_free(facts: &CardFacts) -> Option<u64> {
    facts.free_now
}

/// The placement report of an opened card.
pub(crate) fn report(facts: &CardFacts) -> NvidiaResult<PlacementCapabilitiesRepr> {
    if facts.total_memory == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "the card reports no memory",
        ));
    }
    // a card that shares the host's memory: what it had before the backend took anything less what the backend holds
    // (an opened card's facts); for a card's description alone, the host's available memory now
    let shared = facts.report_free.or_else(|| {
        facts
            .integrated
            .then(crate::driver::host_available_memory)
            .flatten()
    });
    let live = if shared.is_none() {
        live_free(facts)
    } else {
        None
    };
    let free = shared
        .or(live)
        .map_or(facts.total_memory, |a| a.min(facts.total_memory));
    let headroom = if live.is_some() {
        DRIVER_HEADROOM_LIVE
    } else {
        DRIVER_HEADROOM
    };
    Ok(PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<PlacementCapabilitiesRepr>(),
        tier_count: PlacementCapabilitiesRepr::ONE_TIER,
        reserved: 0,
        device_free: free,
        device_total: facts.total_memory,
        host_free: 0,
        host_total: 0,
        allocation_granule: GRANULE,
        alignment: GRANULE,
        driver_headroom: headroom.min(facts.total_memory),
        block_positions: u64::from(CUDA_POOL_BLOCK_POSITIONS),
        prefill_chunk_positions: LONGEST_PASS_OF_ANY_ENGINE,
    })
}

/// The cache pairs the engine holds: f16 keys beside f16 values (bit 0).
pub(crate) const fn cache_encodings() -> CacheEncodingRowRepr {
    CacheEncodingRowRepr {
        struct_size: std::mem::size_of::<CacheEncodingRowRepr>(),
        // f16 beside f16 (bit 0) and, for a dense model, E4M3 beside E4M3 (bit 8)
        pairs: 1 | (1 << 8),
        reserved: 0,
    }
}

/// Whether a shape is a speech model's: no recurrence and no rotary embedding (Whisper's learned and stored positions),
/// which the engine sizes as a dense model plus [`speech_extra_bytes`].
pub(crate) const fn is_speech(shape: &ModelShapeRepr) -> bool {
    shape.recurrence_present == 0 && shape.rotary_dim == 0
}

/// The patches of one image row (a 2 x 2 merge group): a tower's `context` is its most patches, its rows a quarter of them.
pub(crate) const VISION_PATCHES_PER_ROW: u64 = 4;

/// The blocks of a tower's region pool when the host named no pool size (`POOL_WHOLE`): two images of the most rows,
/// 2 x 4,096 rows = 512 blocks of 16 rows, 83.9 MB, whatever the number of seats. The host's `POOL_POSITIONS`, `POOL_FIT_BUDGET`
/// and `POOL_FIT_DEVICE` name another size.
pub(crate) const VISION_DEFAULT_POOL_BLOCKS: u64 = 512;

/// The device memory a vision tower holds beyond its weights: the window buffers for the most patches a window holds
/// (`shape.context`). A tower has no decode step, no cache and no pool; the seats' regions are the host's ledger
/// (`get_cross_region`).
pub(crate) fn vision_working_bytes(shape: &ModelShapeRepr) -> u64 {
    let narrow = |value: u64| usize::try_from(value).unwrap_or(usize::MAX / 2);
    crate::vision::scratch_bytes_for(
        narrow(shape.hidden),
        narrow(shape.query_heads),
        narrow(shape.feed_forward),
        768,
        narrow(shape.context),
    )
}

/// The device memory a post-norm encoder holds beyond its weights: the step buffers of a pass of its whole window
/// ([`post_norm_step_allocations`]). It has no cache and no pool; its shape alone reads as a speech model's.
pub(crate) fn post_norm_working_bytes(shape: &ModelShapeRepr, integrated: bool) -> u64 {
    let narrow = |value: u64| usize::try_from(value).unwrap_or(usize::MAX / 8);
    let post_norm = crate::post_norm::NvidiaPostNormShape {
        hidden: narrow(shape.hidden),
        heads: narrow(shape.query_heads),
        feed_forward: narrow(shape.feed_forward),
        layers: narrow(shape.layers),
        positions: narrow(shape.context),
        vocabulary: narrow(shape.vocabulary),
        epsilon: f32::from_bits(shape.epsilon_bits),
    };
    post_norm_step_allocations(&post_norm, integrated)
        .into_iter()
        .sum()
}

/// **A vision tower's card memory by part**, from the vision block of its resident metadata: the buffers of its largest
/// window ([`crate::vision::NvidiaVisionShape::step_sizes`]) and its weights as the cut lays them out in half precision,
/// whatever the file stores them in.
fn tower_working_parts(
    vision: &tenta_execution_artifact::VisionMetadata,
    integrated: bool,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let shape = crate::vision::NvidiaVisionShape::of(vision)
        .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
    let patches = usize::try_from(vision.max_patches()).map_err(|_| NvidiaRefusal::TooLarge)?;
    let steps = shape.step_sizes(patches);
    Ok(tower_parts(steps, shape.weight_sizes(), integrated))
}

/// Nano's tower the same way, from the metadata that says how each of its tensors is stored
/// ([`crate::nano_vision::NanoVisionShape`]).
fn nano_tower_working_parts(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    integrated: bool,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let shape = crate::nano_vision::NanoVisionShape::of(metadata)
        .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
    Ok(tower_parts(
        shape.step_sizes(),
        shape.weight_sizes(),
        integrated,
    ))
}

/// A tower's parts: its step buffers and its weights. Its region pool is the host's to size; it has no cache, no graph and
/// no page-locked memory, and the text model's working set holds the context they share.
fn tower_parts(
    steps: Vec<u64>,
    weights: Vec<u64>,
    integrated: bool,
) -> tenta_pool_runtime::WorkingParts {
    tenta_pool_runtime::WorkingParts {
        pass_scratch: crate::engine::held_allocations(steps, integrated),
        device_weights: crate::engine::held_bytes(weights, integrated),
        ..tenta_pool_runtime::WorkingParts::default()
    }
}

/// The memory a speech model's engine holds beyond the dense engine's working set: the encoder's buffers for one 30 s
/// window (the widest mel taken as 128 bins), the decoder's rows and the logits of every row, and the token embedding's
/// second copy (row-major beside the tile-major head). Zero for any other model. The seats' cross regions and self
/// caches are the host's ledger (`SpeechMetadata::seat_bytes`), not this figure.
pub(crate) fn speech_extra_bytes(shape: &ModelShapeRepr, limits: &EngineLimits) -> u64 {
    if !is_speech(shape) {
        return 0;
    }
    let (d, rows, vocabulary) = (shape.hidden, limits.max_rows as u64, shape.vocabulary);
    let (p, frames, bins) = (1500_u64, 3000_u64, 128_u64);
    let columns = (frames * bins * 3).max(p * 3 * d);
    let encoder_f32 = columns + frames * d + frames * bins + 12 * p * d;
    let encoder_f16 = 3 * p * d;
    let input_half = columns.max(p * 4 * d).max(rows * 4 * d);
    let decoder_f32 = rows * 13 * d + rows * vocabulary.div_ceil(16) * 16 + 5 * rows;
    4 * (encoder_f32 + decoder_f32) + 2 * (encoder_f16 + input_half + vocabulary * d)
}

/// **Why a road Gemma 4's program does not take on this backend is refused** (ADR-0016 amendment of 2026-12-02,
/// slice 6): a group placed without its manifest (its ranks are the residency rule's layered cut of it), an E4M3
/// key/value cache on a card of no target the backend builds (or keys and values in two encodings), and the key/value disk tier below the card (role 21: the coordinator's ruling
/// of 2026-12-03, until the program runs a staged pass). The host store (role 19) is taken on one whole card under the
/// one byte budget since 2026-12-08: a seat past the card spills its full lanes' blocks into it and the attention reads
/// them where they lie (ADR-0069 amendment of 2026-12-08).
pub(crate) const GEMMA4_GROUP_BY_MANIFEST: &str = "a Gemma 4 text model's tensor group (profile kind 16) is placed by \
     the residency rule's layered cut of its manifest: the hybrid engine's group placement does not price it";
pub(crate) const GEMMA4_HALF_POOL: &str = "a Gemma 4 pool holds its keys and values in one encoding, half precision or \
     E4M3, and E4M3 on a card of a target the backend builds (sm_86, sm_89, sm_121a)";
pub(crate) const GEMMA4_NO_DISK_TIER: &str = "a Gemma 4 pool takes no key/value disk tier below the NVIDIA card \
     (role 21): its program runs no pass staged from the disk";
pub(crate) const GEMMA4_NO_PROJECTION_BUILD: &str = "a Gemma 4 text model (profile kind 16) runs on an NVIDIA card whose \
     per-layer F16 projection has a measured build (sm_86, sm_89, sm_121a): this card's architecture has none";

/// **Why the `Stream` engine's pool takes no key/value disk tier** (role 21): its host store (role 19) is read where it
/// lies, and no pass of the engine stages a block from the disk, as Gemma 4's program on the dense engine.
pub(crate) const STREAM_NO_DISK_TIER: &str = "a qwen4-exp pool takes no key/value disk tier below the NVIDIA card \
     (role 21): the stream engine runs no pass staged from the disk";

/// **The entry of a precision plan the `Stream` engine does not take**: a key/value disk store (role 21),
/// [`STREAM_NO_DISK_TIER`], and on a model `spread` over cards (a tensor group or a span by layers) a host store (role 19),
/// [`STREAM_SPREAD_NO_HOST_STORE`]; `None` for a plan it runs (one card's host store among them).
pub(crate) fn stream_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    spread: bool,
) -> Option<&'static str> {
    if crate::plugin::precision::kv_disk_store_of(plan).is_some() {
        return Some(STREAM_NO_DISK_TIER);
    }
    (spread && crate::plugin::precision::kv_host_store(plan).is_some())
        .then_some(STREAM_SPREAD_NO_HOST_STORE)
}

/// **Why a `qwen4-exp` model spread over cards takes no host store** (role 19): its tensor group and its span by layers
/// run outside the one byte budget (counted exceptions) and spill on no road, so a plan or a load that names one is refused
/// by name, at the plan or at the spread word, whichever comes second.
pub(crate) const STREAM_SPREAD_NO_HOST_STORE: &str = "a qwen4-exp model spread over cards (a tensor group or a span by \
     layers) takes no key/value host store below its cards: its pools spill on no road";

/// **Why a road Muse Glimmer's program does not take on this backend is refused** (TF-P02-141, phase A): a card of no
/// target the backend builds (its per-token INT8 product is built for sm_86, sm_89 and sm_121a), the exact road (its
/// matrices are read with per-token INT8 activations alone, [`crate::dense::muse_glimmer::MUSE_GLIMMER_EXACT_REFUSED`]),
/// an E4M3 cache (its pool is half precision) and a key/value store below the card (role 19 or 21: no pass of its program
/// reads one yet). A tensor group of four (a grid cut in sequence slices) is refused by
/// [`crate::dense::muse_glimmer::MUSE_GLIMMER_SLICES_REFUSED`]; a span by layers runs the routed stream engine alone.
pub(crate) const MUSE_GLIMMER_NO_TARGET: &str = "a Muse Glimmer text model (profile kind 18) runs on an NVIDIA card of a      target the per-token INT8 product is built for (sm_86, sm_89, sm_121a): this card's architecture has none";
pub(crate) const MUSE_GLIMMER_HALF_POOL: &str = "a Muse Glimmer pool holds its keys and values in half precision: its      program reads no E4M3 cache";
pub(crate) const MUSE_GLIMMER_NO_STORE: &str = "a Muse Glimmer pool takes no key/value store below the NVIDIA card      (role 19 or 21): its program reads none yet";

/// **Why a card of `compute_capability` does not run Muse Glimmer's program**: [`MUSE_GLIMMER_NO_TARGET`] where the
/// backend builds no target for it.
pub(crate) fn muse_glimmer_card_refusal(compute_capability: (u32, u32)) -> Option<&'static str> {
    crate::engine::target_of_capability(compute_capability)
        .is_err()
        .then_some(MUSE_GLIMMER_NO_TARGET)
}

/// Whether `plan` requires the exact products of one of `roles`: a native or `f32` entry the load may not answer otherwise.
fn requires_exact(plan: &[tenta_device::plugin::repr::PrecisionRoleRepr], roles: &[u32]) -> bool {
    use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
    plan.iter().any(|entry| {
        roles.contains(&entry.role)
            && matches!(entry.encoding, Role::NATIVE | super::precision::PLAN_F32)
            && entry.requirement == Role::REQUIRED
    })
}

/// Why NemoChonk Nano's vision tower does not load under `--prompt-precision exact`.
pub(crate) const NANO_TOWER_EXACT_REFUSED: &str = "NemoChonk Nano's vision tower on an NVIDIA card multiplies INT8 \
     activation blocks by its Q8_0 matrices and has no exact products: start the server without --prompt-precision exact, \
     or without --mmproj";

/// **The entry of a precision plan Nano's tower does not take**, by its sentence: the exact prompt, required.
pub(crate) fn nano_tower_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<&'static str> {
    use tenta_device::plugin::repr::precision_role as role;
    requires_exact(plan, &[role::PROMPT_ACTIVATION]).then_some(NANO_TOWER_EXACT_REFUSED)
}

/// **The entry of a precision plan Muse Glimmer's program does not take**, by its sentence: the exact road (a required
/// native or `f32` entry of `prompt-activation` or `decode-activation`, `--prompt-precision exact` or
/// `--decode-precision exact`), a required E4M3 cache, or a key/value store below the card (role 19 or 21); `None` for a
/// plan it runs (a preferred E4M3 cache is answered half precision, [`gemma4_cache_falls_back`]).
pub(crate) fn muse_glimmer_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<&'static str> {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};

    if requires_exact(plan, &[role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]) {
        return Some(crate::dense::muse_glimmer::MUSE_GLIMMER_EXACT_REFUSED);
    }
    if plan
        .iter()
        .any(|entry| is_e4m3_cache(entry) && entry.requirement == Role::REQUIRED)
    {
        return Some(MUSE_GLIMMER_HALF_POOL);
    }
    (crate::plugin::precision::kv_disk_store_of(plan).is_some()
        || crate::plugin::precision::kv_host_store(plan).is_some())
    .then_some(MUSE_GLIMMER_NO_STORE)
}

/// **Why a card of `compute_capability` does not run Gemma 4's program**: [`GEMMA4_NO_PROJECTION_BUILD`] where its
/// per-layer projection has no build for the card's target (or the backend has no kernels for it); `None` on sm_86,
/// sm_89 and sm_121a.
pub(crate) fn gemma4_card_refusal(compute_capability: (u32, u32)) -> Option<&'static str> {
    let target = crate::engine::target_of_capability(compute_capability).ok();
    target
        .and_then(|target| crate::emitter::kernels::gemma4_projection::gemv_build(target, 1))
        .is_none()
        .then_some(GEMMA4_NO_PROJECTION_BUILD)
}

/// **The entry of a precision plan Gemma 4's program does not take**, by its sentence: a key/value disk store (role 21),
/// [`GEMMA4_NO_DISK_TIER`], or a required E4M3 key/value cache where the card does not build its pool of codes
/// (`codes_built`: a card of a known target, [`gemma4_codes_built`]), [`GEMMA4_HALF_POOL`]; `None` for a plan it runs (a host
/// store, role 19, and a preferred E4M3 cache, which [`gemma4_cache_falls_back`] answers half precision there, among
/// them).
pub(crate) fn gemma4_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    codes_built: bool,
) -> Option<&'static str> {
    if crate::plugin::precision::kv_disk_store_of(plan).is_some() {
        return Some(GEMMA4_NO_DISK_TIER);
    }
    // a preferred cache (a release's declaration) falls back to half precision there: only a required one is refused
    let required = plan.iter().any(|entry| {
        is_e4m3_cache(entry)
            && entry.requirement == tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED
    });
    (crate::plugin::precision::kv_e4m3(plan) && required && !codes_built)
        .then_some(GEMMA4_HALF_POOL)
}

/// Whether `entry` asks a cache role in E4M3.
fn is_e4m3_cache(entry: &tenta_device::plugin::repr::PrecisionRoleRepr) -> bool {
    use tenta_device::plugin::repr::precision_role as role;
    matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE)
        && entry.encoding == crate::plugin::precision::PLAN_E4M3
}

/// **A preferred E4M3 cache Gemma 4's card does not build falls back to half precision** (ADR-0050 amendment of
/// 2026-12-15): where `codes_built` is false, each preferred E4M3 cache entry of `plan` is answered native (half
/// precision), `NOT_COMPUTED`, so the load cuts a half-precision pool; a required one was refused before
/// ([`gemma4_plan_refusal`]).
pub(crate) fn gemma4_cache_falls_back(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    answers: &mut [tenta_device::plugin::repr::PrecisionRoleRepr],
    codes_built: bool,
) {
    use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
    if codes_built {
        return;
    }
    for (entry, answer) in plan.iter().zip(answers) {
        if is_e4m3_cache(entry) && entry.requirement != Role::REQUIRED {
            *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        }
    }
}

/// **Whether a card of `compute_capability` builds Gemma 4's pool of E4M3 codes** (ADR-0050 amendment of 2026-12-15):
/// every target the backend builds: sm_121a's readers widen a pair of codes in one conversion, sm_86's and sm_89's place
/// them by integer operations into the same halves.
pub(crate) fn gemma4_codes_built(compute_capability: Option<(u32, u32)>) -> bool {
    compute_capability
        .is_some_and(|capability| crate::engine::target_of_capability(capability).is_ok())
}

/// **The engine shape of a closed Gemma 4 text shape, priced by its rows** (ADR-0016 amendment of 2026-12-02): the
/// wire shape carries its widest figures (E2B's 35 layers of 512 key/value elements, 3.9 times what its owning layers
/// hold), so the dense engine's figures are its `tenta_pool_runtime::KvRows` (a pool pair, a slot of the lanes
/// `KvRows::lanes` lays the pool out by, a "layer" of one key/value head of the row's elements: E2B's lane is 3 rows of
/// 512) beside the block's widths, the shape `DenseEngine::from_gemma4` gives its program; `None` for a shape with no
/// layout, and a layout of no size refused by the shared sentence (`tenta_pool_runtime::LAYOUT_OF_NO_SIZE`), never
/// priced by its widest figures.
fn layered_engine_shape(shape: &ModelShapeRepr) -> Option<NvidiaResult<EngineShape>> {
    match tenta_pool_runtime::layered_of(shape) {
        Ok(None) => None,
        Ok(Some(tenta_pool_runtime::LayeredShape::Gemma4 { shape, block })) => {
            Some(gemma4_engine_of(&shape, &block))
        }
        Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { shape, block })) => {
            Some(muse_glimmer_engine_of(&shape, &block))
        }
        Err(why) => Some(Err(NvidiaRefusal::PlacementUnanswered(why))),
    }
}

/// **The engine shape of a Muse Glimmer block and its honest shape**, priced by its own rows as Gemma 4's
/// ([`gemma4_engine_of`]): a pool pair a slot of the lanes `KvRows::lanes` lays the pool out by (the sliding layers'
/// ring lane and the full layers' lane), a "layer" one key/value head of the row's elements, beside the block's widths
/// (one card's share, the whole).
///
/// # Errors
/// A shape that states no key/value rows, or a row past 32 bits.
pub(crate) fn muse_glimmer_engine_of(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::MuseGlimmerMetadata,
) -> NvidiaResult<EngineShape> {
    let rows = tenta_pool_runtime::KvRows::of(honest).ok_or(NvidiaRefusal::PlacementUnanswered(
        "the Muse Glimmer shape states no key/value rows",
    ))?;
    let row = u32::try_from(rows.row_elements())
        .map_err(|_| NvidiaRefusal::PlacementUnanswered("a width past 32 bits"))?;
    Ok(EngineShape {
        layers: rows.lanes().width(),
        hidden: block.hidden,
        q_heads: block.query_heads,
        kv_heads: 1,
        head_dim: row,
        rotary_dim: rows.row_elements(),
        rope_base: f32::from_bits(block.rope_base_bits),
        eps: f32::from_bits(block.epsilon_bits),
        width: 0,
        key_heads: 0,
        value_heads: 0,
        taps: 0,
        interval: 1,
        vocabulary: block.vocabulary,
        feed_forward: block.feed_forward,
    })
}

/// **The engine shape of rank `share` of a Muse Glimmer group** ([`muse_glimmer_engine_of`] over the rank's pool shape
/// `honest`, `residency::layered_pool_shape`): its query heads and feed-forward columns its share's.
///
/// # Errors
/// What [`muse_glimmer_engine_of`] refuses.
pub(crate) fn muse_glimmer_rank_engine(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::MuseGlimmerMetadata,
    share: &crate::dense::muse_glimmer::MuseGlimmerShare,
) -> NvidiaResult<EngineShape> {
    Ok(EngineShape {
        q_heads: share.query_heads(),
        feed_forward: share.feed_forward_width(),
        ..muse_glimmer_engine_of(honest, block)?
    })
}

/// **The engine shape of a Gemma 4 block and its honest shape** ([`layered_engine_shape`]'s figures): a closed size's, or
/// a tensor group rank's (`crate::tp::gemma4_group`, its own heads and feed-forward), priced by its own rows.
///
/// # Errors
/// A shape that states no key/value rows, or a row past 32 bits.
pub(crate) fn gemma4_engine_of(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::Gemma4Metadata,
) -> NvidiaResult<EngineShape> {
    let rows = tenta_pool_runtime::KvRows::of(honest).ok_or(NvidiaRefusal::PlacementUnanswered(
        "the Gemma 4 shape states no key/value rows",
    ))?;
    let row = u32::try_from(rows.row_elements())
        .map_err(|_| NvidiaRefusal::PlacementUnanswered("a width past 32 bits"))?;
    Ok(EngineShape {
        layers: rows.lanes().width(),
        hidden: block.hidden,
        q_heads: block.query_heads,
        kv_heads: 1,
        head_dim: row,
        rotary_dim: rows.row_elements(),
        rope_base: f32::from_bits(block.full_rope_base_bits),
        eps: f32::from_bits(block.epsilon_bits),
        width: 0,
        key_heads: 0,
        value_heads: 0,
        taps: 0,
        interval: 1,
        vocabulary: block.vocabulary,
        feed_forward: block
            .layers
            .iter()
            .map(|layer| layer.feed_forward)
            .max()
            .unwrap_or(0),
    })
}

/// The engine shape a placement shape names, or the reason the engine does not run it.
pub(crate) fn engine_shape(shape: &ModelShapeRepr) -> NvidiaResult<EngineShape> {
    if shape.gdp != [0; 4] {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "GDP requires dedicated placement",
        ));
    }
    if let Some(layered) = layered_engine_shape(shape) {
        return layered;
    }
    let narrow = |value: u64| {
        u32::try_from(value).map_err(|_| NvidiaRefusal::PlacementUnanswered("a width past 32 bits"))
    };
    let dense = shape.recurrence_present == 0;
    if dense {
        // the dense engine rotates whole heads; a speech model (no rotary embedding at all) is sized as a dense one
        if !is_speech(shape) && shape.rotary_dim != shape.head_dim {
            return Err(NvidiaRefusal::PlacementUnanswered(
                "a rotary over part of the head is not a shape the dense engine runs",
            ));
        }
    } else if shape.recurrence_full_attention_interval == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "the engine runs the hybrid recurrence-and-attention shape or the dense one only",
        ));
    }
    Ok(EngineShape {
        layers: usize::try_from(shape.layers)
            .map_err(|_| NvidiaRefusal::PlacementUnanswered("layers"))?,
        hidden: narrow(shape.hidden)?,
        q_heads: narrow(shape.query_heads)?,
        kv_heads: narrow(shape.kv_heads)?,
        head_dim: narrow(shape.head_dim)?,
        rotary_dim: if is_speech(shape) {
            usize::try_from(shape.head_dim)
                .map_err(|_| NvidiaRefusal::PlacementUnanswered("head"))?
        } else {
            usize::try_from(shape.rotary_dim)
                .map_err(|_| NvidiaRefusal::PlacementUnanswered("rotary"))?
        },
        rope_base: f32::from_bits(shape.rope_base_bits),
        eps: f32::from_bits(shape.epsilon_bits),
        width: if dense {
            0
        } else {
            narrow(shape.recurrence_state)?
        },
        key_heads: if dense {
            0
        } else {
            narrow(shape.recurrence_key_heads)?
        },
        value_heads: if dense {
            0
        } else {
            narrow(shape.recurrence_value_heads)?
        },
        taps: if dense {
            0
        } else {
            narrow(shape.recurrence_conv_kernel)?
        },
        interval: if dense {
            1
        } else {
            usize::try_from(shape.recurrence_full_attention_interval)
                .map_err(|_| NvidiaRefusal::PlacementUnanswered("interval"))?
        },
        vocabulary: narrow(shape.vocabulary)?,
        feed_forward: narrow(shape.feed_forward)?,
    })
}

/// What one pool block costs for `shape`: every attention layer holds a key and a value of `kv_elements` values a
/// position, two bytes a value. **A Gemma 4 pool is priced as the card builds it** (`codes_built`, [`gemma4_codes_built`]):
/// an E4M3 cache a card that builds no code pool is asked falls back to half precision at the seal
/// ([`gemma4_cache_falls_back`]), so its blocks are priced at two bytes an element, never at the codes' one.
pub(crate) fn kv_block_bytes(
    shape: &ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
    codes_built: bool,
) -> NvidiaResult<KvBlockBytesRepr> {
    let e4m3 = key_encoding == KvBlockBytesRepr::ENCODING_FP8_E4M3
        && value_encoding == KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if !e4m3
        && (key_encoding != KvBlockBytesRepr::ENCODING_FP16
            || value_encoding != KvBlockBytesRepr::ENCODING_FP16)
    {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "the engine's cache holds f16 keys beside f16 values, or E4M3 beside E4M3, and no other pair",
        ));
    }
    if crate::plugin::nano::is_nano(shape) {
        return crate::plugin::nano::kv_block_bytes(key_encoding, value_encoding);
    }
    // **a layered pool's block is its rows'** (`KvRows`: E2B's 9 rows of 512 half-precision elements, 16,384 bytes a
    // row's block a side; Muse Glimmer's 2 rows of 256), never the wire shape's widest figures
    if let Some(layered) =
        tenta_pool_runtime::layered_of(shape).map_err(NvidiaRefusal::PlacementUnanswered)?
    {
        let rows = tenta_pool_runtime::KvRows::of(layered.shape()).ok_or(
            NvidiaRefusal::PlacementUnanswered("the layered shape states no key/value rows"),
        )?;
        // an E4M3 pool's element is its code, a byte, on a card that builds Gemma 4's code pool; elsewhere (and always
        // for Muse Glimmer's half pool) the seal cuts half precision, two bytes
        let codes =
            matches!(layered, tenta_pool_runtime::LayeredShape::Gemma4 { .. }) && codes_built;
        let side = rows
            .block_bytes(
                u64::from(CUDA_POOL_BLOCK_POSITIONS),
                if e4m3 && codes { 1 } else { 2 },
            )
            .filter(|bytes| *bytes > 0)
            .ok_or(NvidiaRefusal::PlacementUnanswered(
                "a block past 64 bits or of no bytes",
            ))?;
        return Ok(KvBlockBytesRepr {
            struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
            key_encoding,
            value_encoding,
            block_positions: u64::from(CUDA_POOL_BLOCK_POSITIONS),
            cache_layers: rows.rows() as u64,
            key_bytes_per_block: side,
            value_bytes_per_block: side,
            key_slack_bytes: 0,
            value_slack_bytes: 0,
            // the table's blocks at a table block's bytes, a lane's block over its slots' both halves: the programs place a
            // block in 64 bits
            most_pool_bytes: tenta_pool_runtime::table_reach(
                crate::dense::LAYERED_BLOCK_OFFSET,
                &[side],
                2 * side * rows.lanes().width() as u64,
            ),
        });
    }
    let engine = engine_shape(shape)?;
    if e4m3 && !crate::engine::kv_e4m3_width_served(engine.head_dim) {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "the E4M3 cache is built for heads that are a multiple of 64 up to 256, and every width the flash attention serves where it is the attention",
        ));
    }
    let cache_layers = engine.attention_layers() as u64;
    if cache_layers == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "a shape with no attention layer",
        ));
    }
    let per_block = if e4m3 {
        Some(crate::emitter::kernels::kv_e4m3::block_bytes(
            engine.kv_heads,
            CUDA_POOL_BLOCK_POSITIONS,
            engine.head_dim,
        ))
    } else {
        shape
            .kv_elements
            .checked_mul(u64::from(CUDA_POOL_BLOCK_POSITIONS))
            .and_then(|v| v.checked_mul(2))
    }
    .filter(|v| *v > 0)
    .ok_or(NvidiaRefusal::PlacementUnanswered(
        "a block past 64 bits or of no bytes",
    ))?;
    let key_bytes_per_block = per_block.saturating_add(index_lane_bytes(shape)?);
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: u64::from(CUDA_POOL_BLOCK_POSITIONS),
        cache_layers,
        key_bytes_per_block,
        value_bytes_per_block: per_block,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        // **a `qwen4-exp` pool's reach** (ABI 74): the blocks its table and kernels address at a block's bytes over every
        // cached layer, so a span by layers, whose stages number one block count over a few layers each, is cut there
        // (`plan_workspace` refuses a pool past it by name); every other model answers none
        most_pool_bytes: if shape.stream.stream_present != 0 {
            crate::plugin::models::addressable_pool_blocks(
                u64::from(engine.kv_heads) * u64::from(engine.head_dim),
            )
            .saturating_mul(cache_layers)
            .saturating_mul(key_bytes_per_block.saturating_add(per_block))
        } else {
            0
        },
    })
}

/// **A `qwen4-exp` block's indexer lane, a layer** (`stream::StreamEngineShape::index_lane_bytes`: the pooled `f16` key of
/// each of the block's indexer blocks), priced as part of the block's key half; zero for every other shape. The lane is
/// `f16` over a pool of codes too (`stream::StreamEngineShape::kv_e4m3`): only the keys and values are codes.
fn index_lane_bytes(shape: &ModelShapeRepr) -> NvidiaResult<u64> {
    let stream = &shape.stream;
    if stream.stream_present == 0 {
        return Ok(0);
    }
    if stream.index_block == 0
        || !u64::from(CUDA_POOL_BLOCK_POSITIONS).is_multiple_of(stream.index_block)
    {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "an indexer block that does not divide a pool block",
        ));
    }
    Ok(u64::from(CUDA_POOL_BLOCK_POSITIONS) / stream.index_block * stream.index_head_dim * 2)
}

/// **The records of `P` one seat of `shape` takes** (ADR-0069 step 7's `Pricing::seat_records`, [`NvidiaPricing`]'s
/// answer): its recurrent state page, every delta layer's window (`taps x channels`, `f32`, all `taps` of the
/// convolution kept) and state (`state_value_bytes` a value), the engine's own figure
/// ([`crate::engine::EngineShape::seat_state_bytes_in`], what `snapshot_page_bytes` and the one-budget page maps count a
/// seat by: the maps' granule rounding is the arenas' fixed slack, `one_budget_fixed_slack`, charged beside the seats);
/// and its verify lane (a copy of the same, one lane-major run in whole [`crate::engine::ALLOCATION_GRANULE`]s) only
/// once the lanes are records of `P` ([`crate::engine::VERIFY_LANES_ARE_RECORDS`]; zero today: the lanes are the
/// seal's one allocation, priced by the working set). A drafter's ring is no record of the target's shape: the host
/// charges it from the drafter's plan (`planned_drafter_seat_ring`). `None` for a model with no recurrence and a shape
/// the engine does not run.
#[must_use]
pub fn one_budget_seat_records(
    shape: &ModelShapeRepr,
    state_value_bytes: u32,
) -> Option<tenta_pool_runtime::SeatRecords> {
    seat_records_of(
        shape,
        state_value_bytes,
        crate::engine::VERIFY_LANES_ARE_RECORDS,
    )
}

/// [`one_budget_seat_records`] with the switch named (`lanes_are_records`), for the tests to read both roads.
fn seat_records_of(
    shape: &ModelShapeRepr,
    state_value_bytes: u32,
    lanes_are_records: bool,
) -> Option<tenta_pool_runtime::SeatRecords> {
    if shape.recurrence_present == 0 {
        return None;
    }
    if crate::plugin::nano::is_nano(shape) {
        return crate::plugin::nano::seat_records();
    }
    let engine = engine_shape(shape).ok()?;
    // **the stream engine's page** (`stream::StreamEngineShape::page_record_bytes`: every GDN layer's state and window, the n-gram
    // history and every QSA layer's ring of raw indexer keys, in one run of whole granules), the engine's own figure; its
    // verify lane is a shadow page beside it, a record of `P` (group 22, `stream::verify`)
    if shape.stream.stream_present != 0 {
        let stream = crate::stream::StreamEngineShape::of_repr(&engine, shape).ok()?;
        let format = if state_value_bytes == 2 {
            crate::emitter::kernels::recurrence::StateFormat::F16
        } else {
            crate::emitter::kernels::recurrence::StateFormat::F32
        };
        let page = stream.page_record_bytes(format, crate::engine::ALLOCATION_GRANULE);
        return Some(tenta_pool_runtime::SeatRecords {
            state: page,
            verify: page,
        });
    }
    let state = engine.seat_state_bytes_in(state_value_bytes);
    if state == 0 {
        return None;
    }
    let verify = if lanes_are_records {
        crate::engine::verify_lane_record_bytes(&engine, state_value_bytes)
    } else {
        0
    };
    Some(tenta_pool_runtime::SeatRecords { state, verify })
}

/// **The verify lanes a one-budget workspace's seal allocates and its working set prices**: the plan's `verify-lanes` count
/// (`None`: [`crate::engine::VERIFY_LANES`]), at most that, never cut by the id bound, so the priced figure has no slope in the
/// seats and holds every lane the seal can allocate (the seal takes the least of it and the ids).
#[must_use]
pub(crate) fn one_budget_verify_lanes(planned: Option<u64>) -> usize {
    let most = crate::engine::VERIFY_LANES;
    planned.map_or(most, |lanes| {
        usize::try_from(lanes).unwrap_or(usize::MAX).min(most)
    })
}

/// The engine's limits for a workspace of `seats` seats over `positions`, a prefill chunk of `chunk_tokens`, a packed
/// prompt pass of `packed_rows` rows (`packed_prompt_rows`) and the verify lanes the host asked for (`verify_lanes`,
/// the `verify-lanes` role's seats; `None` keeps every seat's lane, at most 32: [`honoured_verify_lanes`]).
pub(crate) fn engine_limits_rows(
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    packed_rows: u64,
    verify_lanes: Option<u64>,
) -> NvidiaResult<EngineLimits> {
    let narrow = |value: u64| {
        usize::try_from(value)
            .map_err(|_| NvidiaRefusal::PlacementUnanswered("a size past the host width"))
    };
    if seats == 0 || chunk_tokens == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered("no seat or no chunk"));
    }
    let blocks = positions
        .div_ceil(u64::from(CUDA_POOL_BLOCK_POSITIONS))
        .max(1);
    let seats_n = narrow(seats)?;
    // a count past the host width asks more than any engine holds: every seat's lane
    let asked = verify_lanes.map(|lanes| usize::try_from(lanes).unwrap_or(usize::MAX));
    Ok(EngineLimits {
        seats: seats_n,
        pool_blocks: narrow(blocks.saturating_mul(seats))?,
        max_blocks: narrow(blocks)?,
        max_rows: narrow(chunk_tokens.max(packed_rows).max(PASS_LOGIT_ROWS as u64))?,
        verify_lanes: honoured_verify_lanes(seats_n, asked),
        state_pages: 0,
        attention_accumulate: None,
    })
}

/// **The rows an engine of `max_rows` rows steps at most where the plan offers a seat prompt words up to `offered`**
/// (ADR-0050 amendment of 2026-12-08): the packed pass no wider than the widest word offered, so the pass scratch is that
/// word's, never narrower than the workspace's chunk or the logit rows (`max(chunk, logits, min(packed, offered))`, as
/// [`engine_limits_rows`] is `max(chunk, packed, logits)`). Where 1,024 is offered beside a packed pass of 1,024 nothing
/// changes.
///
/// # Errors
/// A figure past the host width.
pub(crate) fn offered_pass_rows(
    max_rows: usize,
    chunk_tokens: u64,
    offered: u64,
) -> NvidiaResult<usize> {
    let cap = usize::try_from(offered.max(chunk_tokens).max(PASS_LOGIT_ROWS as u64))
        .map_err(|_| NvidiaRefusal::PlacementUnanswered("a size past the host width"))?;
    Ok(max_rows.min(cap))
}

/// **The least card memory budget for a model's recurrent state pages**: 8 GiB, which is 54 seats of Qwen 3.8 27B
/// (about 150 MiB each), more than any card of this fleet derives slots for; a larger card allows a quarter of its
/// memory. It is a stand-in for the memory figure the host will hand over.
pub(crate) const STATE_POOL_BYTES_FLOOR: u64 = 8 << 30;

/// `limits` with the recurrent state pages one memory budget holds (at most one a seat, at least one): the seats a
/// workspace names are an id range and decide nothing about the memory of the pool.
pub(crate) fn with_state_pool(
    mut limits: EngineLimits,
    engine: &EngineShape,
    card_total: Option<u64>,
) -> EngineLimits {
    let page = engine.seat_state_bytes();
    if page == 0 {
        return limits;
    }
    let budget = STATE_POOL_BYTES_FLOOR.max(card_total.unwrap_or(0) / 4);
    let pages = usize::try_from(budget / page).unwrap_or(usize::MAX).max(1);
    limits.state_pages = pages.min(limits.seats);
    limits
}

/// **The rows of the packed prompt pass of an engine on a card**, decided in this one place and used by the working-set
/// words, the load (`plan_workspace`) and the tensor placement alike, so that they agree.
///
/// - A **hybrid** engine (recurrent layers) takes its architecture's wide pass ([`WIDE_PASSES`]: 1,024 rows on sm_86) when the
///   working set it adds is at most the table's fraction of the card (the 0.8B and 4B, not the 27B).
/// - Any other **hybrid** engine takes the floor, 256 rows, unless the card has room for a 512-row pass (the
///   working set it adds at most a sixty-fourth of the card: the GB10), so that a chunk and its riders share a pass: its working set is dominated by every seat's
///   recurrent state (about 318 MB a seat for the 27B), a wider pass buys no prefill speed (256 against 512 rows:
///   the same time to first token, 2.80 against 2.79 s on a 3090) and costs slots (10 against 7 on one 24 GiB card).
/// - A **dense** engine takes the wide pass unless the working set it adds over the floor's is more than an eighth of
///   the card's memory; the added part depends on the shape and the rows alone, never on seats, positions or the
///   recurrent state's width, so the answer is the same at every slot count the host tries and the working set stays
///   monotonic in seats. An unknown card (`None`) is not narrowed.
///
/// A constant rule of the card and the shape: the developer switch `TENTA_NVIDIA_PACKED_ROWS` that overrode both is deleted
/// by the no-environment rule (a wider pass for an architecture is a row of its table, [`wide_pass_rows`]).
/// The rows of a hybrid engine's packed pass on a card of `card_total` bytes (`None`: unknown, the floor): the wide pass of
/// its architecture's table entry where the shape fits it ([`wide_pass_rows`]), else the floor or the 512 of a big card.
fn hybrid_packed_rows(
    engine: &EngineShape,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    let wide = wide_pass_rows(engine, card_total, compute_capability, ranks);
    if wide > 0 {
        return wide;
    }
    match card_total {
        Some(total) if total >= HYBRID_WIDE_MIN_CARD => HYBRID_WIDE_ROWS,
        _ => PACKED_PROMPT_ROWS_FLOOR,
    }
}

/// The widest packed pass any model takes on a card: the bound a drafter's buffers
/// are sized for before the model is known.
#[must_use]
pub fn packed_pass_ceiling(card_total: Option<u64>, compute_capability: Option<(u32, u32)>) -> u64 {
    let card = match card_total {
        Some(total) if total >= HYBRID_WIDE_MIN_CARD => HYBRID_WIDE_ROWS,
        _ => PACKED_PROMPT_ROWS_FLOOR,
    };
    card.max(wide_pass_ceiling(compute_capability))
}

/// **The post-norm encoder's step buffers on the card** (`post_norm::NvidiaPostNormEngine::from_tensors`), each as the build
/// lays it out: a pass of the shape's most rows.
pub(crate) fn post_norm_step_allocations(
    shape: &crate::post_norm::NvidiaPostNormShape,
    integrated: bool,
) -> Vec<u64> {
    crate::engine::held_allocations(
        crate::post_norm::step_buffer_sizes(shape.hidden, shape.feed_forward, shape.pass_rows()),
        integrated,
    )
}

/// **The card allocations a whole-input encoder's step buffers make** (the memory contract's C6): the encoder shape the
/// seal builds from the resident `metadata` (`span::encoder_shape_of` under the attention the `plan` chooses, its longest
/// input a seat's row over `window` positions) and the activations the `plan` and the `manifest` choose (`precision::encoder_activation` over
/// `activations_of`), each buffer as the build lays it out (`engine::held`). `None` for a profile the encoder does not
/// run. The pricing word answers it beside the resident metadata it is asked with (ABI 58).
#[must_use]
pub fn encoder_step_allocations(
    profile: &str,
    metadata: &tenta_execution_artifact::ResidentMetadata,
    manifest: &tenta_execution_artifact::ExecutionManifest,
    window: u64,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    integrated: bool,
) -> Option<Vec<u64>> {
    if super::post_norm_profile(profile) {
        let shape = crate::post_norm::NvidiaPostNormShape::of(metadata.post_norm.as_ref()?).ok()?;
        return Some(post_norm_step_allocations(&shape, integrated));
    }
    if !super::encoder_profile(profile) {
        return None;
    }
    let shape = engine_shape(&super::model_load::shape_repr(&metadata.shape)).ok()?;
    let max_blocks =
        usize::try_from(window.div_ceil(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS)) + 1)
            .ok()?;
    let resident = tenta_execution_artifact::resident_profiles()
        .ok()?
        .iter()
        .find(|candidate| candidate.name == profile)?;
    let choice = super::model_load::activations_of(manifest, resident);
    let super::precision::ActivationChoice::Encoder { integer } = choice else {
        return None;
    };
    let (_, answers) = super::precision::resolve(plan, false, choice).ok()?;
    let activation = super::precision::encoder_activation(plan, &answers, integer);
    // the attention the load builds (the plan's f32 attention, else half): it decides whether long inputs run in passes
    let attention = if super::precision::prompt_attention(plan, &answers)
        == super::precision::PromptAttention::F32
    {
        crate::encoder::EncoderAttention::F32
    } else {
        crate::encoder::EncoderAttention::Half
    };
    let encoder =
        super::span::encoder_shape_of(profile, &shape, metadata, max_blocks, attention).ok()?;
    Some(crate::engine::held_allocations(
        encoder.step_buffer_sizes(activation),
        integrated,
    ))
}

/// **The rows a model of `shape`'s engine steps at most**, a prompt pass of `chunk_tokens` on a card of `card_total` bytes
/// and `compute_capability` (`ranks` the ranks of its group, 1 on one card): [`engine_limits_rows`]'s rule over the packed
/// pass ([`packed_prompt_rows`]), the one the seal cuts the engine by, and so the rows an attached drafter's buffers are
/// cut for. A shape the hybrid engine does not read is priced at the packed pass's floor.
#[must_use]
pub fn engine_pass_rows(
    shape: &ModelShapeRepr,
    chunk_tokens: u64,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    let packed = engine_shape(shape).map_or(PACKED_PROMPT_ROWS_FLOOR, |engine| {
        packed_prompt_rows(&engine, card_total, compute_capability, ranks)
    });
    engine_limits_rows(1, 1, chunk_tokens.max(1), packed, None)
        .map_or(packed, |limits| limits.max_rows as u64)
        + rider_rows(shape, ranks)
}

/// The rows of the packed pass of a model of `shape` on a card, the environment variable included; the serving host reads
/// this same answer (`tenta`'s mixed rounds).
#[must_use]
pub fn packed_pass_rows(
    shape: &ModelShapeRepr,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    engine_shape(shape).map_or(PACKED_PROMPT_ROWS_FLOOR, |engine| {
        packed_prompt_rows(&engine, card_total, compute_capability, ranks)
    })
}

pub(crate) fn packed_prompt_rows(
    engine: &EngineShape,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    ranks: u64,
) -> u64 {
    if !engine.is_dense() {
        return hybrid_packed_rows(engine, card_total, compute_capability, ranks);
    }
    let working = |rows: u64| {
        engine_limits_rows(1, 2048, NVIDIA_PROMPT_PASS, rows, None)
            .map(|limits| engine.working_bytes_in(&limits, 4))
    };
    let Some(total) = card_total else {
        return PACKED_PROMPT_ROWS;
    };
    let (Ok(floor), budget) = (
        working(PACKED_PROMPT_ROWS_FLOOR),
        total / PACKED_ROWS_CARD_FRACTION,
    ) else {
        return PACKED_PROMPT_ROWS_FLOOR;
    };
    let mut rows = PACKED_PROMPT_ROWS;
    while rows > PACKED_PROMPT_ROWS_FLOOR {
        if working(rows).is_ok_and(|bytes| bytes.saturating_sub(floor) <= budget) {
            return rows;
        }
        rows /= 2;
    }
    PACKED_PROMPT_ROWS_FLOOR
}

/// The working set of the engine for a shape: the step buffers, every seat's recurrent state and window, the rotary
/// table and the block tables, outside the KV pool, in the card's pages.
pub(crate) fn working_set(
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    integrated: bool,
) -> NvidiaResult<WorkingSetRepr> {
    working_set_in(
        shape,
        seats,
        positions,
        chunk_tokens,
        4,
        None,
        card_total,
        compute_capability,
        integrated,
    )
}

/// **The limits the working-set words price**: the engine of `engine` cut for `(seats, positions, chunk_tokens)` with
/// the packed pass of its card ([`packed_prompt_rows`]), `verify_lanes` verify lanes asked for and the state pages one
/// memory budget holds ([`with_state_pool`]); the one function the words and the card test build their limits with.
pub(crate) fn working_limits(
    engine: &EngineShape,
    (seats, positions, chunk_tokens): (u64, u64, u64),
    verify_lanes: Option<u64>,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
) -> NvidiaResult<EngineLimits> {
    let rows = packed_prompt_rows(engine, card_total, compute_capability, 1);
    let mut limits = with_state_pool(
        engine_limits_rows(seats, positions, chunk_tokens, rows, verify_lanes)?,
        engine,
        card_total,
    );
    // a seat's row of blocks holds one past its window, as the seal cuts it (`plan_workspace`): the tables and rows an id
    // or a pass sizes by it are priced at that row
    limits.max_blocks += 1;
    Ok(limits)
}

/// [`working_set`] with the recurrent state stored in `state_value_bytes` bytes a value (a plan's `recurrent-state`)
/// and `verify_lanes` verify lanes asked for (a plan's `verify-lanes` seats; `None` every seat's, at most 32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn working_set_in(
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    state_value_bytes: u32,
    verify_lanes: Option<u64>,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    integrated: bool,
) -> NvidiaResult<WorkingSetRepr> {
    // No streamed cut: the word names neither the pool's blocks nor a resident prefix (the pool is cut after the working
    // set is priced), and no plan role or pool kind asks a model to stream, so the workspace holds no host bytes.
    working_set_in_mode(
        PoolMode::Seats,
        shape,
        (seats, positions, chunk_tokens),
        state_value_bytes,
        verify_lanes,
        card_total,
        compute_capability,
        None,
        integrated,
    )
}

/// **A streamed cut of a model's pool**: its blocks and the resident ones (the blocks past them live in the registered
/// host store of the streamed key/value history), the slots of a ring and the rows a seat past the ring steps at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StreamedCut {
    pub pool_blocks: u64,
    pub resident_blocks: u64,
    pub ring_slots: u32,
    pub part_rows: u32,
    /// Whether the pool holds E4M3 codes.
    pub kv_e4m3: bool,
    /// The slots of each staging set a disk tier's stage window reads into, cut out of the same grant as the store
    /// ([`store_cut_beside_stage_sets`]); zero without a tier.
    pub stage_slots: u32,
    /// The blocks a side of each spill set holds where the store is the disk tier (one depth: the window's largest
    /// split, [`crate::engine::tier_store::spill_sets_bytes`]); zero elsewhere.
    pub spill_set_blocks: u32,
    /// **The bytes of each attention layer's lane a store slot holds past its keys and values** (the `Stream` engine's
    /// indexer lane, which a spilled block takes into the store with it, [`index_lane_bytes`]); zero for every other
    /// engine.
    pub lane_bytes: u64,
}

/// The most slots a streamed cut's ring holds: a step stages its streamed span through the ring in rounds of these slots.
pub(crate) const STREAM_RING_SLOTS: u32 = 4_096;

/// **The streamed cut of a host KV store of `granted` bytes** (plan role `kv-host-store`, ABI 50): the `resident_blocks`
/// of the pool stay on the card, and the blocks past them are the most whose store fits the granted bytes, every attention
/// layer's keys and values of `block_bytes_per_layer` (summed over a tensor group's ranks) and the store's one spare block.
/// The ring holds [`STREAM_RING_SLOTS`] slots, or the streamed blocks where they are fewer, and a seat past it steps at most
/// `part_rows` rows (the engine's widest step). `None` where the bytes hold no block past the spare.
pub(crate) fn kv_host_store_cut(
    granted: u64,
    (attention_layers, block_bytes_per_layer): (usize, u64),
    resident_blocks: u64,
    part_rows: u32,
    kv_e4m3: bool,
) -> Option<StreamedCut> {
    let block = (attention_layers as u64).checked_mul(block_bytes_per_layer)?;
    let streamed = granted.checked_div(block)?.checked_sub(1)?;
    if streamed == 0 {
        return None;
    }
    Some(StreamedCut {
        pool_blocks: resident_blocks.checked_add(streamed)?,
        resident_blocks,
        ring_slots: u32::try_from(streamed)
            .map_or(STREAM_RING_SLOTS, |blocks| blocks.min(STREAM_RING_SLOTS)),
        part_rows,
        kv_e4m3,
        stage_slots: 0,
        spill_set_blocks: 0,
        lane_bytes: 0,
    })
}

/// **The host store's bytes and the staging sets' slots a grant of role 19's `granted` bytes holds beside a disk tier of
/// `tier_bytes`** (decision 8 of ADR-0069's amendment of 2026-11-23): the role's bytes are every byte of host memory the
/// pool holds below the card, so the sets of the tier's stage window come out of them. A set holds one ring load's tier
/// blocks, one attention layer's keys and values a slot (`block_bytes_per_layer`), [`STAGE_SETS`] of them: as many slots
/// as a load stages at most (the ring's most, the tier's slots, the served window's `window_blocks`), cut so that the
/// store keeps at least as many streamed blocks as a set's slots and its spare (one block of every attention layer
/// each): the ring, which the store's blocks size, then holds a set's slots. `(granted, 0)` where the bytes hold no set
/// slot beside that.
///
/// [`STAGE_SETS`]: tenta_pool_runtime::stage_reads::STAGE_SETS
pub(crate) fn store_cut_beside_stage_sets(
    granted: u64,
    (attention_layers, block_bytes_per_layer): (usize, u64),
    tier_bytes: u64,
    window_blocks: u64,
) -> (u64, u32) {
    let slot_bytes = (attention_layers as u64).saturating_mul(block_bytes_per_layer);
    let set_slot_bytes =
        (tenta_pool_runtime::stage_reads::STAGE_SETS as u64).saturating_mul(block_bytes_per_layer);
    if slot_bytes == 0 || set_slot_bytes == 0 {
        return (granted, 0);
    }
    let wanted = u64::from(STREAM_RING_SLOTS)
        .min(tier_bytes / slot_bytes)
        .min(window_blocks);
    // `k` set slots leave the store `(granted - k * set) / slot - 1` streamed blocks, at least `k` up to this many
    let most = granted.saturating_sub(slot_bytes) / (slot_bytes + set_slot_bytes);
    let slots = wanted.min(most);
    (
        granted - slots * set_slot_bytes,
        u32::try_from(slots).unwrap_or(u32::MAX),
    )
}

/// **The streamed cut the working-set word prices for a granted host KV store** (`plan_working_set_bytes` under a plan
/// naming `kv-host-store`): [`kv_host_store_cut`] of the model's pool blocks over every attention layer, with no resident
/// block (the pool is the host's to cut, and the store holds the blocks past it whatever it is) and a seat past the ring
/// stepping the widest step the word's limits price. Where a disk tier of `tier_bytes` lies below the store, the staging
/// sets of its stage window are cut out of the grant first, as the seal cuts them
/// ([`crate::plugin::span::stream_past_the_pool`]): the cut's ring holds no more than a set's slots. A `qwen4-exp` shape's
/// store slot holds every attention layer's indexer lane beside its keys and values ([`index_lane_bytes`], the cut's
/// `lane_bytes`), as the `Stream` engine's store lays it out. `None` for a shape no engine runs or bytes that hold no
/// block.
pub(crate) fn planned_streamed_cut(
    shape: &ModelShapeRepr,
    granted: u64,
    (seats, positions, chunk_tokens): (u64, u64, u64),
    verify_lanes: Option<u64>,
    (card_total, compute_capability): (u64, (u32, u32)),
    kv_e4m3: bool,
    tier_bytes: Option<u64>,
) -> Option<StreamedCut> {
    let engine = engine_shape(shape).ok()?;
    let limits = working_limits(
        &engine,
        (seats, positions, chunk_tokens),
        verify_lanes,
        Some(card_total),
        Some(compute_capability),
    )
    .ok()?;
    let block_bytes = crate::engine::pool_block_bytes_of(&engine, kv_e4m3);
    let lane_bytes = index_lane_bytes(shape).ok()?;
    let (store_bytes, stage_slots) = tier_bytes.map_or((granted, 0), |tier_bytes| {
        store_cut_beside_stage_sets(
            granted,
            (engine.attention_layers(), block_bytes),
            tier_bytes,
            limits.max_blocks as u64,
        )
    });
    let cut = kv_host_store_cut(
        store_bytes,
        (engine.attention_layers(), block_bytes + lane_bytes),
        0,
        u32::try_from(limits.max_rows).ok()?,
        kv_e4m3,
    )?;
    Some(StreamedCut {
        ring_slots: if stage_slots > 0 {
            cut.ring_slots.min(stage_slots)
        } else {
            cut.ring_slots
        },
        stage_slots,
        lane_bytes,
        ..cut
    })
}

/// **The streamed cut the working-set word prices for a store that is the disk tier** (one depth, the GB10: role 21's
/// `tier_bytes` and no host store, `engine::tier_store`): no block past the card lives in host memory (the store's one
/// spare slot aside, [`crate::engine::streamed_store_bytes`] of no block), and the bounce sets the tier's blocks pass
/// through are the cut's `stage_slots` ([`crate::engine::tier_store::bounce_set_slots`] of the tier's whole slots, the
/// served window's blocks, the ring's most and the window's largest split; [`stage_sets_bytes`] of them is
/// [`crate::engine::tier_store::bounce_sets_bytes`], the figure the engine pins them by); the ring is a set's slots and a
/// seat past it steps the widest step, and the spill road's own sets hold the split a side (`spill_set_blocks`). Under the one byte budget the rings are records of `P`, priced by no working set.
/// `None` for a shape no engine runs, bytes that hold no slot, or a split the ring cannot hold (the attach refuses it).
pub(crate) fn planned_one_depth_cut(
    shape: &ModelShapeRepr,
    tier_bytes: u64,
    (seats, positions, chunk_tokens): (u64, u64, u64),
    verify_lanes: Option<u64>,
    (card_total, compute_capability): (u64, (u32, u32)),
    kv_e4m3: bool,
) -> Option<StreamedCut> {
    let engine = engine_shape(shape).ok()?;
    let limits = working_limits(
        &engine,
        (seats, positions, chunk_tokens),
        verify_lanes,
        Some(card_total),
        Some(compute_capability),
    )
    .ok()?;
    let block_bytes = crate::engine::pool_block_bytes_of(&engine, kv_e4m3);
    let slots = crate::engine::tier_store::tier_store_slots(
        tier_bytes,
        (engine.attention_layers() as u64).checked_mul(block_bytes)?,
        0,
    );
    let split = crate::engine::tier_store::largest_split_blocks(
        crate::engine::target_of_capability(compute_capability).ok()?,
        engine.kv_heads,
        limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
    );
    let set_slots = crate::engine::tier_store::bounce_set_slots(
        slots,
        limits.max_blocks,
        STREAM_RING_SLOTS,
        split,
    )
    .filter(|_| slots > 0)?;
    Some(StreamedCut {
        pool_blocks: 0,
        resident_blocks: 0,
        ring_slots: set_slots,
        part_rows: u32::try_from(limits.max_rows).ok()?,
        kv_e4m3,
        stage_slots: set_slots,
        spill_set_blocks: u32::try_from(split).ok()?,
        lane_bytes: 0,
    })
}

/// The host bytes of a stage window's staging sets of `slots` slots each: [`STAGE_SETS`] sets, one attention layer's
/// keys and values of `block_bytes_per_layer` a slot, the bytes the engine pins for them
/// at the disk tier's opening ([`crate::engine::Engine::open_disk_tier`]).
///
/// [`STAGE_SETS`]: tenta_pool_runtime::stage_reads::STAGE_SETS
pub(crate) const fn stage_sets_bytes(slots: u32, block_bytes_per_layer: u64) -> u64 {
    (tenta_pool_runtime::stage_reads::STAGE_SETS as u64)
        .saturating_mul(slots as u64)
        .saturating_mul(block_bytes_per_layer)
}

/// **The host bytes a workspace of `engine` holds beyond its weights** (`WorkingSetRepr::host_held_bytes`, ABI 50): the
/// streamed key/value store of a streamed cut ([`crate::engine::streamed_store_bytes`], the figure the engine registers,
/// its slots' lanes with them: the cut's `lane_bytes`) and the staging sets of a disk tier's stage window cut beside it ([`stage_sets_bytes`]), and where the store is the
/// tier its spill sets beside the bounce sets ([`crate::engine::tier_store::spill_sets_bytes`] of a pool side's block),
/// nothing without one.
pub(crate) fn host_held_bytes(engine: &EngineShape, cut: Option<StreamedCut>) -> u64 {
    cut.map_or(0, |cut| {
        let block_bytes = crate::engine::pool_block_bytes_of(engine, cut.kv_e4m3);
        crate::engine::streamed_store_bytes(
            engine.attention_layers(),
            (block_bytes, cut.lane_bytes),
            cut.pool_blocks.saturating_sub(cut.resident_blocks),
        ) + stage_sets_bytes(cut.stage_slots, block_bytes)
            + crate::engine::tier_store::spill_sets_bytes(
                cut.spill_set_blocks as usize,
                block_bytes / 2,
            )
    })
}

/// **The registrations of [`host_held_bytes`], one entry a piece**: the store's chunks and spare block
/// ([`crate::engine::streamed_store_pieces`], [`crate::engine::streamed_store_bytes`] together), the stage window's sets
/// (two of each of its [`STAGE_SETS`] sets, [`stage_sets_bytes`] together) and the spill sets
/// ([`crate::engine::tier_store::spill_sets_bytes`] together), as the engine registers them.
///
/// [`STAGE_SETS`]: tenta_pool_runtime::stage_reads::STAGE_SETS
fn host_held_pieces(engine: &EngineShape, cut: Option<StreamedCut>, mapped: bool) -> Vec<u64> {
    cut.map_or_else(Vec::new, |cut| {
        let block_bytes = crate::engine::pool_block_bytes_of(engine, cut.kv_e4m3);
        let stage_set = u64::from(cut.stage_slots) * (block_bytes / 2);
        let spill_set = u64::from(cut.spill_set_blocks) * (block_bytes / 2);
        crate::engine::streamed_store_pieces(
            engine.attention_layers(),
            (block_bytes, cut.lane_bytes),
            cut.pool_blocks.saturating_sub(cut.resident_blocks),
            mapped,
        )
        .into_iter()
        .chain(std::iter::repeat_n(
            stage_set,
            2 * tenta_pool_runtime::stage_reads::STAGE_SETS,
        ))
        .chain(std::iter::repeat_n(
            spill_set,
            2 * crate::engine::tier_store::SPILL_SETS,
        ))
        .collect()
    })
}

/// **The page-locked host buffers the engine a model of `shape` and resident `profile` is built on holds for `limits`,
/// one entry a registration**: a decoder engine's ([`EngineShape::host_pinned_pieces`], its row staging a table row a lane
/// of the lanes [`layered_lane_count`] names); none for a speech model's or a tower's engine, nor for a whole-input
/// encoder's or the post-norm cross-encoder's (an encoder `profile`'s engine holds no logits block, no pick or row staging
/// and no transfer bank). With no profile named the shape alone answers, a decoder's figure.
pub(crate) fn page_locked_pieces(
    shape: &ModelShapeRepr,
    engine: &EngineShape,
    limits: &EngineLimits,
    profile: Option<&str>,
) -> Vec<u64> {
    if is_speech(shape)
        || profile.is_some_and(|profile| {
            super::encoder_profile(profile) || super::post_norm_profile(profile)
        })
    {
        return Vec::new();
    }
    engine.host_pinned_pieces(limits, layered_lane_count(shape))
}

/// [`working_set_in`] under a pool mode: [`PoolMode::Seats`] is every pool kind on the wire today, the figure of the
/// asked seats' state pages and verify lanes; [`PoolMode::OneBudget`] (reached from tests until the wire pool kind of the
/// memory plan's S2 maps onto it) has no slope in the seats but the block table an id holds. A streamed cut prices the
/// host store it holds ([`host_held_bytes`]) and the card bytes beside the pool its rings, tables and records take
/// ([`crate::engine::streamed_device_bytes`]). [`NvidiaPricing`]'s answer, with nothing beside the shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn working_set_in_mode(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    (seats, positions, chunk_tokens): (u64, u64, u64),
    state_value_bytes: u32,
    verify_lanes: Option<u64>,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    streamed: Option<StreamedCut>,
    integrated: bool,
) -> NvidiaResult<WorkingSetRepr> {
    use tenta_pool_runtime::Pricing as _;
    NvidiaPricing.working_set(
        shape,
        &NvidiaCardQuery {
            mode,
            seats,
            positions,
            chunk_tokens,
            state_value_bytes,
            verify_lanes,
            card_total,
            compute_capability,
            streamed,
            integrated,
            beside: None,
        },
    )
}

/// **What the pricing word reads beside the shape** (ABI 57 and 58): the model's manifest, the resident metadata it
/// names (decoded for pricing, granting nothing) and the precision plan, which price the weights as the engine uploads
/// them and a whole-input encoder's step buffers.
pub(crate) struct PricedBeside {
    pub(crate) manifest: tenta_execution_artifact::ExecutionManifest,
    pub(crate) metadata: Option<tenta_execution_artifact::ResidentMetadata>,
    pub(crate) plan: Vec<tenta_device::plugin::repr::PrecisionRoleRepr>,
}

/// **What else one card's working set depends on** ([`working_set_in_mode`]'s arguments past the shape, and what the
/// pricing word reads beside it).
pub(crate) struct NvidiaCardQuery {
    pub(crate) mode: PoolMode,
    pub(crate) seats: u64,
    pub(crate) positions: u64,
    pub(crate) chunk_tokens: u64,
    /// The bytes a value of the recurrent state is stored in (a plan's `recurrent-state`).
    pub(crate) state_value_bytes: u32,
    /// The verify lanes a plan's `verify-lanes` names (`None`: a lane a seat, at most 32).
    pub(crate) verify_lanes: Option<u64>,
    pub(crate) card_total: Option<u64>,
    pub(crate) compute_capability: Option<(u32, u32)>,
    pub(crate) streamed: Option<StreamedCut>,
    /// Whether the card shares the host's memory.
    pub(crate) integrated: bool,
    pub(crate) beside: Option<PricedBeside>,
}

/// **How the card counts and charges one allocation**: in the pages of [`GRANULE`] its placement report states (the
/// figures the lists name are already what each allocation takes on the card, [`crate::engine::held_allocations`]).
pub(crate) const fn nvidia_charge() -> tenta_pool_runtime::AllocationCharge {
    tenta_pool_runtime::AllocationCharge {
        page: GRANULE,
        granule: GRANULE,
    }
}

impl From<tenta_pool_runtime::PricedPastSixtyFourBits> for NvidiaRefusal {
    fn from(_: tenta_pool_runtime::PricedPastSixtyFourBits) -> Self {
        Self::PlacementUnanswered("a working set past 64 bits")
    }
}

/// **The bytes a value of the recurrent state is priced at in a seat's records** ([`NvidiaPricing`]'s
/// `seat_records`, which sees the shape alone): `f32`, the widest the engine stores (a tensor group's state, and
/// `--state-precision f32`), so the figure holds every format; a one-card seat at the default f16
/// ([`crate::plugin::precision`]'s `default_state`) maps its state half as wide.
pub const SEAT_RECORD_STATE_VALUE_BYTES: u32 = 4;

/// **NVIDIA's pricing through the shared model** (ADR-0069 step 7): its card's page, its engines' allocation lists by
/// part ([`card_working_parts`]) and the records of `P` a seat takes ([`one_budget_seat_records`] at
/// [`SEAT_RECORD_STATE_VALUE_BYTES`]: the state page, and the verify lane only once the lanes are records of `P`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NvidiaPricing;

/// **A seat's records of `P` as the host charges them** (`backend::stated_seat_records`), read through
/// [`NvidiaPricing`]'s `Pricing::seat_records` as AMD's and the Apple GPU's are: the state page, and with `verifies` its
/// verify lane (zero while the lanes are the seal's allocation); `None` for a model without a recurrence.
#[must_use]
pub fn seat_record_bytes(shape: &ModelShapeRepr, verifies: bool) -> Option<u64> {
    tenta_pool_runtime::Pricing::seat_records(&NvidiaPricing, shape)
        .map(|records| records.of(verifies))
}

impl tenta_pool_runtime::Pricing for NvidiaPricing {
    type Shape = ModelShapeRepr;
    type Query = NvidiaCardQuery;
    type Error = NvidiaRefusal;

    fn charge(&self) -> tenta_pool_runtime::AllocationCharge {
        nvidia_charge()
    }

    fn parts(
        &self,
        shape: &ModelShapeRepr,
        query: &NvidiaCardQuery,
    ) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
        card_working_parts(shape, query)
    }

    fn seat_records(&self, shape: &ModelShapeRepr) -> Option<tenta_pool_runtime::SeatRecords> {
        one_budget_seat_records(shape, SEAT_RECORD_STATE_VALUE_BYTES)
    }
}

/// **One card's working set, by the part ABI 51 names each allocation under** ([`NvidiaPricing`]'s `parts`): the
/// engine's pass scratch and graphs ([`EngineShape::working_parts`]), a speech model's encoder and decoder buffers, a
/// streamed cut's rings, tables and records, a tower's window buffers, and the card's runtime overhead (the context,
/// the modules and the driver's rounding, one measured figure an architecture) as code, and the card's page tables of the
/// host memory the start registers as tables ([`registration_tables`], priced as code); the host bytes beside them (a
/// streamed cut's store, the ids' block tables and the decoder engines' page-locked buffers) and the embedding kept in
/// host memory. Beside a manifest the weights as the engine uploads them ([`crate::engine::weights_on_card_bytes`], the
/// embedding's rows past the card where the working set keeps it in host memory) and, beside the resident metadata, a
/// whole-input encoder's step buffers ([`encoder_step_allocations`]) in place of the decoder's.
fn card_working_parts(
    shape: &ModelShapeRepr,
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let NvidiaCardQuery {
        mode,
        seats,
        positions,
        chunk_tokens,
        state_value_bytes,
        verify_lanes,
        card_total,
        compute_capability,
        streamed,
        integrated,
        ref beside,
    } = *query;
    // **a vision tower prices itself** from the block its metadata carries, by its profile
    if let Some(beside) = beside
        && super::model_load::is_tower(&beside.manifest.profile.name)
    {
        let metadata = beside
            .metadata
            .as_ref()
            .ok_or(NvidiaRefusal::PlacementUnanswered(
                "a vision tower asked without its resident metadata",
            ))?;
        if beside.manifest.profile.name == super::model_load::NVIDIA_NANO_TOWER_PROFILE {
            if let Some(why) = nano_tower_plan_refusal(&beside.plan) {
                return Err(NvidiaRefusal::NotComputed(why.to_owned()));
            }
            return nano_tower_working_parts(metadata, integrated);
        }
        let vision = metadata
            .vision
            .as_ref()
            .ok_or(NvidiaRefusal::PlacementUnanswered(
                "a vision tower asked without the metadata that carries its vision block",
            ))?;
        return tower_working_parts(vision, integrated);
    }
    if crate::plugin::nano::is_nano(shape) {
        return crate::plugin::nano::working_parts(query);
    }
    match tenta_pool_runtime::layered_of(shape).map_err(NvidiaRefusal::PlacementUnanswered)? {
        Some(tenta_pool_runtime::LayeredShape::Gemma4 { shape, block }) => {
            return gemma4_working_parts((&shape, &block), query);
        }
        Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { shape, block }) => {
            return muse_glimmer_working_parts((&shape, &block), query);
        }
        None => {}
    }
    // the `qwen4-exp` stream engine prices its own parts (`stream::working_parts`)
    if shape.stream.stream_present != 0 {
        return stream_working_parts(shape, query);
    }
    let engine = engine_shape(shape)?;
    let mut limits = working_limits(
        &engine,
        (seats, positions, chunk_tokens),
        verify_lanes,
        card_total,
        compute_capability,
    )?;
    // under one budget the lanes are the plan's count, not the seats' (the seal allocates them beside the pool)
    if mode == PoolMode::OneBudget {
        limits.verify_lanes = one_budget_verify_lanes(verify_lanes);
    }
    // a streamed cut's rings, tables and the records of a seat past the ring (the figure the engine allocates them by)
    // under one byte budget they are records of `P` (the engine's `one_budget_state_mapped`), priced by no working set
    let streamed_card = match (
        streamed.filter(|_| mode == PoolMode::Seats),
        compute_capability,
    ) {
        (None, _) => 0,
        (Some(cut), Some(capability)) => crate::engine::streamed_device_bytes(
            &engine,
            &limits,
            (
                crate::engine::target_of_capability(capability).map_err(|_| {
                    NvidiaRefusal::PlacementUnanswered("a streamed cut on a card without kernels")
                })?,
                cut.kv_e4m3,
            ),
            (cut.ring_slots, cut.part_rows),
        ),
        (Some(_), None) => {
            return Err(NvidiaRefusal::PlacementUnanswered(
                "a streamed cut without the card's compute capability",
            ));
        }
    };
    let target = compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    // the graphs' row is the weights' the manifest's profile names (none beside the word: the K-quant row, the larger)
    let weights = crate::engine::GraphWeights::of_profile(
        beside
            .as_ref()
            .map(|beside| beside.manifest.profile.name.as_str()),
    );
    let mut parts = engine.working_parts(
        &limits,
        state_value_bytes,
        (mode, target, weights),
        integrated,
    );
    parts.pass_scratch.extend(
        [speech_extra_bytes(shape, &limits), streamed_card]
            .into_iter()
            .filter(|bytes| *bytes > 0),
    );
    parts.code.extend(
        Some(super::runtime_overhead::runtime_overhead_bytes(
            compute_capability,
        ))
        .filter(|bytes| *bytes > 0),
    );
    // the hybrid engine's one kernel with a stack, loaded for a file that holds an FP8 matrix
    parts.code.extend(
        Some(super::runtime_overhead::kernel_stack_bytes(
            compute_capability,
            beside.as_ref().is_some_and(|beside| {
                super::hybrid_card_profile(&beside.manifest.profile.name)
                    && beside.manifest.tensors.iter().any(|tensor| {
                        tensor.encoding == tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
                    })
            }),
        ))
        .filter(|bytes| *bytes > 0),
    );
    parts.host_resident_weights = host_resident_embedding_bytes(shape, host_embedding_requested());
    let pinned = page_locked_pieces(
        shape,
        &engine,
        &limits,
        beside
            .as_ref()
            .map(|beside| beside.manifest.profile.name.as_str()),
    );
    // the ids' block tables and the engine's page-locked buffers are host memory beside a streamed cut's store
    parts.host_held = host_held_bytes(&engine, streamed)
        + engine.id_table_bytes(&limits)
        + pinned.iter().sum::<u64>();
    if let Some(beside) = beside {
        let manifest = &beside.manifest;
        let host_rows = (parts.host_resident_weights > 0).then(|| {
            usize::try_from(engine_pass_rows(
                shape,
                chunk_tokens,
                card_total,
                compute_capability,
                1,
            ))
            .unwrap_or(256)
        });
        parts.device_weights = crate::engine::weights_on_card_bytes(
            &manifest.profile.name,
            &manifest.tensors,
            host_rows,
            integrated,
            super::precision::weight_copy_asked(&beside.plan),
        )
        .unwrap_or(0);
        // a whole-input encoder's working set is its step buffers as its build lays them out, over the geometry its
        // resident metadata names (its shape alone reads as a dense decoder's), beside the runtime overhead; its engine
        // records no graph
        if let Some(metadata) = &beside.metadata
            && let Some(steps) = encoder_step_allocations(
                &manifest.profile.name,
                metadata,
                manifest,
                positions,
                &beside.plan,
                integrated,
            )
        {
            parts.pass_scratch = steps;
            parts.graphs = Vec::new();
        }
        // **VoxCPM2 prices its own engine** from its metadata's block ([`crate::voxcpm2::VoxPrice`]): the weights span and
        // the products laid out again from it, the step buffers of a prompt pass and a round, and its recorded graphs'
        // budget (the engine holds its graphs to it); its seats' keys, values and stream records are records of P, and it
        // keeps no dense decoder's buffers or graphs
        if manifest.profile.name == crate::plugin::model_load::NVIDIA_VOXCPM2_PROFILE
            && let Some(metadata) = &beside.metadata
        {
            let price = crate::voxcpm2::VoxPrice::of(metadata, target, integrated)
                .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
            parts.device_weights = price.weights;
            parts.pass_scratch = vec![price.steps];
            parts.graphs = vec![price.graphs];
        }
    }
    // **the embedding the host keeps is registered too** (pinned pages mapped into the card, the review of 022d03e41,
    // its Medium 1): its real length, the manifest's `token_embd.weight` where the metadata came with it, else the
    // statement's bound
    let embedding_pages = if parts.host_resident_weights == 0 {
        0
    } else {
        beside
            .as_ref()
            .and_then(|beside| {
                beside
                    .manifest
                    .tensors
                    .iter()
                    .find(|tensor| tensor.name == "token_embd.weight")
                    .map(|tensor| tensor.length)
            })
            .unwrap_or(parts.host_resident_weights)
    };
    // every host byte but the ids' block tables is registered with the card
    let registered: Vec<u64> = host_held_pieces(&engine, streamed, false)
        .into_iter()
        .chain(pinned)
        .chain(Some(embedding_pages).filter(|bytes| *bytes > 0))
        .collect();
    parts.tables.extend(registration_tables(
        registered,
        beside.as_ref().map(|beside| beside.plan.as_slice()),
        compute_capability,
    ));
    Ok(parts)
}

/// **The chunk the host registers a move pool in** (`tenta_serving::tier_moves::MOVE_CHUNK_BYTES`, a crate the library
/// does not link; the test `the_move_pool_is_priced_in_the_hosts_chunks` holds the two equal): each chunk one registration.
const MOVE_POOL_CHUNK_BYTES: u64 = 256 << 20;

/// **The card's page tables for the host memory a start registers** ([`super::runtime_overhead::registration_table_bytes`]),
/// one entry of the working set's tables (priced as code): the engine's `registered` pieces (its page-locked buffers and a
/// streamed cut's store and sets, the role-19 store the plan names among them), the move pool the `plan` names (role 20,
/// in its whole chunks of [`MOVE_POOL_CHUNK_BYTES`]: the host reserves no part of a chunk), which the start registers on
/// the card before it serves, and what the process's other workspaces register (role 22, `host-registrations`: every
/// card maps every portable registration of its process). The card owes the rule over all of them with one lead, shared
/// among the workspaces on it: the first prices its own pieces beside the others', a later one only the pages its own add
/// to the ones before it on the card. Nothing where the architecture's rule is not measured or nothing is registered.
pub(super) fn registration_tables(
    registered: Vec<u64>,
    plan: Option<&[tenta_device::plugin::repr::PrecisionRoleRepr]>,
    compute_capability: Option<(u32, u32)>,
) -> Option<u64> {
    const CHUNK: u64 = MOVE_POOL_CHUNK_BYTES;
    let move_pool = plan
        .and_then(crate::plugin::precision::move_pool)
        .unwrap_or(0);
    let chunks = usize::try_from(move_pool / CHUNK).unwrap_or(usize::MAX);
    let (beside, before) = plan
        .and_then(crate::plugin::precision::host_registrations)
        .unwrap_or((0, 0));
    let rule = |pieces: Vec<u64>| {
        super::runtime_overhead::registration_table_bytes(compute_capability, pieces, beside)
    };
    let priced_before = if before > 0 { rule(Vec::new()) } else { 0 };
    Some(
        rule(
            registered
                .into_iter()
                .chain(std::iter::repeat_n(CHUNK, chunks))
                .collect(),
        )
        .saturating_sub(priced_before),
    )
    .filter(|bytes| *bytes > 0)
}

/// **The card bytes a layered program allocates at its build for `limits` on `target`** (its step buffers, the dense
/// engine's own: `dense::gemma4_step_buffer_sizes`, `dense::muse_glimmer::muse_glimmer_step_buffer_sizes`; the angle
/// tables are host memory), as the card takes them; `None` for a shape with no layout; a layout of no size, or buffers
/// past 64 bits, refused by name.
pub(crate) fn layered_working_bytes(
    shape: &ModelShapeRepr,
    limits: &EngineLimits,
    target: Option<crate::kernel::Target>,
    integrated: bool,
) -> Option<NvidiaResult<u64>> {
    let sizes = match tenta_pool_runtime::layered_of(shape) {
        Ok(None) => return None,
        Ok(Some(tenta_pool_runtime::LayeredShape::Gemma4 { shape, block })) => {
            crate::dense::gemma4_step_buffer_sizes(
                &shape,
                &block,
                limits,
                target,
                (limits.max_rows, 1, &[]),
            )
        }
        Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { shape, block })) => {
            crate::dense::muse_glimmer::muse_glimmer_step_buffer_sizes(
                &shape,
                &block,
                limits,
                target,
                (limits.max_rows, None),
            )
        }
        Err(why) => return Some(Err(NvidiaRefusal::PlacementUnanswered(why))),
    };
    Some(
        sizes
            .map(|sizes| crate::engine::held::held_bytes(sizes, integrated))
            .ok_or(NvidiaRefusal::PlacementUnanswered(
                "a layered program's step buffers past 64 bits",
            )),
    )
}

/// **The card bytes the `qwen4-exp` stream engine allocates at its build for `limits`** (its step buffers and, outside the
/// one budget, its seats' recurrent pages: [`crate::stream::working_parts`]'s pass scratch in the card's granule); `None`
/// for every other shape, a shape the engine does not run refused by name.
pub(crate) fn stream_working_bytes(
    shape: &ModelShapeRepr,
    limits: &EngineLimits,
    (integrated, one_budget): (bool, bool),
) -> Option<NvidiaResult<u64>> {
    if shape.stream.stream_present == 0 {
        return None;
    }
    let found = engine_shape(shape).and_then(|engine| {
        crate::stream::StreamEngineShape::of_repr(&engine, shape).map_err(|_| {
            NvidiaRefusal::PlacementUnanswered("a qwen4-exp shape the stream engine does not run")
        })
    });
    Some(found.map(|stream| {
        let limits = EngineLimits {
            max_rows: limits.max_rows.min(crate::stream::STREAM_MAX_ROWS),
            ..*limits
        };
        crate::stream::working_parts(&stream, &limits, 4, (integrated, one_budget))
            .pass_scratch
            .iter()
            .sum()
    }))
}

/// **The lanes a layered pool of `shape` is laid out by** (Gemma 4's or Muse Glimmer's, `KvRows::lanes`, a seat's table
/// regions); `None` for every other shape and for a shape that states no key/value rows.
pub(crate) fn layered_kv_lanes(shape: &ModelShapeRepr) -> Option<tenta_pool_runtime::KvLanes> {
    tenta_pool_runtime::layered_of(shape)
        .ok()
        .flatten()
        .and_then(|layered| tenta_pool_runtime::KvRows::of(layered.shape()))
        .map(|rows| rows.lanes())
}

/// **How many lanes a layered pool of `shape` is laid out by** ([`layered_kv_lanes`]); one for every other shape and for
/// a shape that states no key/value rows.
pub(crate) fn layered_lane_count(shape: &ModelShapeRepr) -> usize {
    layered_kv_lanes(shape).map_or(1, |lanes| lanes.lanes().len())
}

/// **The host bytes of a Gemma 4 pool's tables past its first lane**, for `limits` over `lanes` lanes (ADR-0069 amendment
/// of 2026-12-05, decision 8): each seat's rows of its further lanes in the shared block table
/// (`tenta_pool_runtime::block_table_bytes` over a seat's window of `max_blocks` blocks, a row's slack entry with it) and
/// in the dense engine's mirror of the table (`max_blocks` entries a row). Zero for one lane, whose tables are those of
/// every dense engine.
///
/// # Errors
/// A figure past the address space.
pub(crate) fn gemma4_lane_table_bytes(limits: &EngineLimits, lanes: usize) -> NvidiaResult<u64> {
    let further = lanes.saturating_sub(1);
    let past = || NvidiaRefusal::PlacementUnanswered("a Gemma 4 pool's tables past 64 bits");
    let window = limits
        .max_blocks
        .checked_mul(CUDA_POOL_BLOCK_POSITIONS as usize)
        .ok_or_else(past)?;
    let shared = tenta_pool_runtime::block_table_bytes(
        limits.seats,
        further,
        window,
        CUDA_POOL_BLOCK_POSITIONS as usize,
    )
    .map_err(|_| past())?;
    let mirror = (limits.seats as u64)
        .checked_mul(further as u64)
        .and_then(|rows| rows.checked_mul(limits.max_blocks as u64))
        .and_then(|entries| entries.checked_mul(4))
        .ok_or_else(past)?;
    shared.checked_add(mirror).ok_or_else(past)
}

/// **One card's working set of a Gemma 4 text model** (profile kind 16, the dense engine's Gemma 4 program): the pass
/// scratch is every step buffer its build allocates (`dense::gemma4_step_buffer_sizes`: the program's buffers and the
/// engine's own, as the card takes them), the code the card's runtime overhead, no graph priced (the dense engine's are
/// not), the host part the engine's page-locked buffers (the dense engine keeps its block tables on the card) and the two
/// angle tables of every position a seat's row of blocks reaches, mapped host memory the card reads in place
/// (`dense::gemma4_angle_table_pieces`), the tables the card's page tables of what
/// the start registers ([`registration_tables`]) and, beside a manifest, the weights as the build uploads them
/// (`engine::weights_on_card_bytes`). The pool's figures are the shape's rows ([`engine_shape`]). A card with no
/// projection build ([`gemma4_card_refusal`]) and a plan naming a road the program does not take ([`gemma4_plan_refusal`]) are
/// refused by name before anything is priced.
pub(crate) fn gemma4_working_parts(
    (honest, block): (
        &tenta_core_types::ModelShape,
        &tenta_execution_artifact::Gemma4Metadata,
    ),
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    if let Some(why) = query
        .compute_capability
        .and_then(gemma4_card_refusal)
        .or_else(|| {
            query.beside.as_ref().and_then(|beside| {
                gemma4_plan_refusal(&beside.plan, gemma4_codes_built(query.compute_capability))
            })
        })
    {
        return Err(NvidiaRefusal::PlacementUnanswered(why));
    }
    let engine = gemma4_engine_of(honest, block)?;
    let (limits, floor) = layered_limits(
        &engine,
        gemma4_rider_rows(block.per_layer_input == 0, 1),
        query,
    )?;
    gemma4_parts_at((honest, block, 1, &[]), &engine, &limits, floor, query)
}

/// **The limits a layered program of `engine` is sealed at for `query`, and its pass scratch's floor**: the query's
/// seats, positions and chunk, the passes cut to the widest word the plan offers a seat and `riders` decode rows past a
/// whole chunk (a mixed pass's), as the seal cuts them (`models::engine_limits`), and the floor [`pass_scratch_floor`]
/// names.
fn layered_limits(
    engine: &EngineShape,
    riders: u64,
    query: &NvidiaCardQuery,
) -> NvidiaResult<(EngineLimits, Option<usize>)> {
    let mut limits = working_limits(
        engine,
        (query.seats, query.positions, query.chunk_tokens),
        query.verify_lanes,
        query.card_total,
        query.compute_capability,
    )?;
    // the passes cut to the widest word the plan offers a seat, as the seal cuts them (`models::engine_limits`)
    let offered = query
        .beside
        .as_ref()
        .and_then(|beside| crate::plugin::precision::offered_prompt_word(&beside.plan));
    if let Some(offered) = offered {
        limits.max_rows = offered_pass_rows(limits.max_rows, query.chunk_tokens, offered)?;
    }
    // the decode rows a mixed pass holds past a whole chunk, as the seal adds them (`models::engine_limits`)
    limits = with_riders(&limits, riders);
    let floor = pass_scratch_floor(
        (query.mode == PoolMode::OneBudget, query.integrated),
        offered,
        limits.max_rows,
        query.chunk_tokens + riders,
    )?;
    Ok((limits, floor))
}

/// **One card's working set of a Muse Glimmer text model** (profile kind 18, the dense engine's Muse Glimmer program):
/// priced as Gemma 4's is ([`layered_parts_at`]) over its own step buffers
/// (`dense::muse_glimmer::muse_glimmer_step_buffer_sizes`), its one angle table and its weights as the build uploads
/// them (one-run planes, `engine::weights_on_card_bytes`); no riders (it runs no mixed pass). A card of no target
/// ([`muse_glimmer_card_refusal`]) and a plan naming a road the program does not take ([`muse_glimmer_plan_refusal`])
/// are refused by name before anything is priced.
pub(crate) fn muse_glimmer_working_parts(
    (honest, block): (
        &tenta_core_types::ModelShape,
        &tenta_execution_artifact::MuseGlimmerMetadata,
    ),
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    if let Some(why) = query
        .compute_capability
        .and_then(muse_glimmer_card_refusal)
        .or_else(|| {
            query
                .beside
                .as_ref()
                .and_then(|beside| muse_glimmer_plan_refusal(&beside.plan))
        })
    {
        return Err(NvidiaRefusal::PlacementUnanswered(why));
    }
    let engine = muse_glimmer_engine_of(honest, block)?;
    let (limits, floor) = layered_limits(&engine, 0, query)?;
    let target = query
        .compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    let at = |rows: usize| {
        crate::dense::muse_glimmer::muse_glimmer_step_buffer_sizes(
            honest,
            block,
            &limits,
            target,
            (rows, None),
        )
    };
    let angles =
        crate::dense::muse_glimmer::muse_glimmer_angle_table_pieces(block, &limits).to_vec();
    layered_parts_at((honest, &at, angles), &engine, &limits, floor, query)
}

/// **The working set of the `qwen4-exp` stream engine** on one card: its step buffers and, outside the one budget, its
/// seats' recurrent pages ([`crate::stream::working_parts`]; under it the pages are records of `P`), the runtime's code,
/// and the weights the manifest's tensors place on the card. **A host store the plan grants** (role 19, under the one
/// byte budget: the seal takes none outside it, `span::stream_past_the_pool`) is host memory beside them, its keys,
/// values and every QSA layer's indexer lane a slot ([`host_held_bytes`] of the cut, whose `lane_bytes` carry the lanes),
/// one chunk read in place, and the card's page tables of what the start then registers ([`registration_tables`]: the
/// chained round's pinned memory, the rotary table, the store and the plan's move pool). A plan naming a disk tier
/// below the card (role 21) is refused by name ([`STREAM_NO_DISK_TIER`]).
///
/// # Errors
/// A shape the stream engine does not run, a card without its compute capability, or a plan naming a disk tier.
fn stream_working_parts(
    shape: &ModelShapeRepr,
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    if let Some(why) = query
        .beside
        .as_ref()
        .and_then(|beside| stream_plan_refusal(&beside.plan, false))
    {
        return Err(NvidiaRefusal::PlacementUnanswered(why));
    }
    let engine = engine_shape(shape)?;
    let mut limits = working_limits(
        &engine,
        (query.seats, query.positions, query.chunk_tokens),
        query.verify_lanes,
        query.card_total,
        query.compute_capability,
    )?;
    limits.max_rows = limits.max_rows.min(crate::stream::STREAM_MAX_ROWS);
    let stream = crate::stream::StreamEngineShape::of_repr(&engine, shape).map_err(|_| {
        NvidiaRefusal::PlacementUnanswered("a qwen4-exp shape the stream engine does not run")
    })?;
    // under the one budget every id may take a page (`models::plan_workspace`): the pages are records of `P`
    let one_budget = query.mode == PoolMode::OneBudget;
    if one_budget {
        limits.state_pages = 0;
    }
    let mut parts = crate::stream::working_parts(
        &stream,
        &limits,
        query.state_value_bytes,
        (query.integrated, one_budget),
    );
    parts.code.extend(
        Some(super::runtime_overhead::runtime_overhead_bytes(
            query.compute_capability,
        ))
        .filter(|bytes| *bytes > 0),
    );
    // the decode graphs the seal records, one a row count (`stream::graph`)
    let target = query
        .compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    parts.graphs = crate::stream::graph_parts(&stream, &limits, target);
    if let Some(store) = query.streamed.filter(|_| one_budget) {
        parts.host_held = parts
            .host_held
            .saturating_add(host_held_bytes(&engine, Some(store)));
        let registered = crate::stream::pinned_pieces(&stream, &limits, true)
            .into_iter()
            .chain(host_held_pieces(&engine, Some(store), true))
            .collect();
        parts.tables.extend(registration_tables(
            registered,
            query.beside.as_ref().map(|beside| beside.plan.as_slice()),
            query.compute_capability,
        ));
    }
    if let Some(beside) = &query.beside {
        parts.device_weights = crate::engine::weights_on_card_bytes(
            &beside.manifest.profile.name,
            &beside.manifest.tensors,
            None,
            query.integrated,
            super::precision::weight_copy_asked(&beside.plan),
        )
        .unwrap_or(0);
    }
    Ok(parts)
}

/// **Each stage's working set of a span by layers** (ABI 56 `plan_stage_working_set`): NemoChonk Nano's from its manifest,
/// and the routed stream's.
///
/// # Errors
/// As [`stream_stage_working_sets`] and `nano::stage_working_parts`.
pub(crate) fn stage_working_sets(
    shape: &ModelShapeRepr,
    query: &NvidiaCardQuery,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    stages: &[std::ops::Range<usize>],
) -> NvidiaResult<Vec<tenta_device::plugin::repr::WorkingSetRepr>> {
    if !crate::plugin::nano::is_nano(shape) {
        return stream_stage_working_sets(shape, query, plan, stages);
    }
    let ends: Vec<_> = stages.iter().map(|layers| layers.end).collect();
    crate::plugin::nano::stage_working_parts(query, &ends)?
        .iter()
        .map(|parts| Ok(tenta_pool_runtime::price(parts, nvidia_charge())?))
        .collect()
}

/// **Each stage's working set of a `qwen4-exp` span by layers** (ABI 56 `plan_stage_working_set`): a stage's own engine
/// (`stream::stage_working_parts`) with the card's runtime overhead and its decode graphs; no weights (the host's ledger
/// charges each stage its layers' own, `stage_weights`). Every model that spans no layers is refused by name, as the seal
/// refuses its span.
///
/// # Errors
/// A model that is not a stream, a plan the stream refuses, or a figure past the host width.
pub(crate) fn stream_stage_working_sets(
    shape: &ModelShapeRepr,
    query: &NvidiaCardQuery,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    stages: &[std::ops::Range<usize>],
) -> NvidiaResult<Vec<tenta_device::plugin::repr::WorkingSetRepr>> {
    if shape.stream.stream_present == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "a span by layers runs only the qwen4-exp stream engine and NemoChonk Nano on this backend",
        ));
    }
    if let Some(why) = stream_plan_refusal(plan, true) {
        return Err(NvidiaRefusal::PlacementUnanswered(why));
    }
    let engine = engine_shape(shape)?;
    let mut limits = working_limits(
        &engine,
        (query.seats, query.positions, query.chunk_tokens),
        query.verify_lanes,
        query.card_total,
        query.compute_capability,
    )?;
    limits.max_rows = limits.max_rows.min(crate::stream::STREAM_MAX_ROWS);
    // a span verifies nothing: its seal holds no verify lanes (`models::seal`)
    limits.verify_lanes = 0;
    let whole = crate::stream::StreamEngineShape::of_repr(&engine, shape).map_err(|_| {
        NvidiaRefusal::PlacementUnanswered("a qwen4-exp shape the stream engine does not run")
    })?;
    let target = query
        .compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    stages
        .iter()
        .map(|layers| {
            let stream = whole.stage(layers.clone()).map_err(|_| {
                NvidiaRefusal::PlacementUnanswered("a stage the stream engine does not cut")
            })?;
            let mut parts = crate::stream::stage_working_parts(
                &stream,
                &limits,
                query.state_value_bytes,
                query.integrated,
            );
            parts.code.extend(
                Some(super::runtime_overhead::runtime_overhead_bytes(
                    query.compute_capability,
                ))
                .filter(|bytes| *bytes > 0),
            );
            parts.graphs = crate::stream::graph_parts(&stream, &limits, target);
            Ok(tenta_pool_runtime::price(&parts, nvidia_charge())?)
        })
        .collect()
}

/// **The floor word of the pass scratch** (the coordinator's design of 2026-12-08): under the one byte budget on a
/// discrete card, where the plan offers a seat words wider than its chunk, the rows the permanent scratch holds (the
/// chunk, or the logit rows: [`offered_pass_rows`] with nothing offered), the rows past it up to the engine's widest pass
/// `max_rows` a record of `P` mapped while a seat seated wider writes its prompt (`StepTails`); `None` where the scratch
/// is whole (another mode, a card that shares the host's memory, no offered word, or a floor that is the widest). The one
/// rule the working set's price and the seal's build read.
///
/// # Errors
/// A figure past the host width.
pub(crate) fn pass_scratch_floor(
    (one_budget, integrated): (bool, bool),
    offered: Option<u64>,
    max_rows: usize,
    chunk_tokens: u64,
) -> NvidiaResult<Option<usize>> {
    if !one_budget || integrated || offered.is_none() {
        return Ok(None);
    }
    let floor = offered_pass_rows(max_rows, chunk_tokens, 0)?;
    Ok((floor < max_rows).then_some(floor))
}

/// **The host pieces Gemma 4's program of `(honest, block)` registers with its card at `limits`**, one entry a
/// registration: the engine's page-locked buffers (a table row a lane of `honest`'s lanes), the two angle tables the card
/// reads in place, and the pieces of the host store `store` names. `None` for a block that names no sliding and full
/// layers.
pub(crate) fn gemma4_registered_pieces(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::Gemma4Metadata,
    engine: &EngineShape,
    limits: &EngineLimits,
    store: Option<StreamedCut>,
) -> Option<Vec<u64>> {
    let angles = crate::dense::gemma4_angle_table_pieces(block, limits)?;
    Some(layered_registered_pieces(
        honest,
        angles.to_vec(),
        engine,
        limits,
        store,
    ))
}

/// **The host pieces a rank of a Muse Glimmer group registers with its card at `limits`** (its engine shape `engine`,
/// [`muse_glimmer_rank_engine`]): its page-locked buffers and its one angle table; a group's ranks take no store.
pub(crate) fn muse_glimmer_registered_pieces(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::MuseGlimmerMetadata,
    engine: &EngineShape,
    limits: &EngineLimits,
) -> Vec<u64> {
    let angles = crate::dense::muse_glimmer::muse_glimmer_angle_table_pieces(block, limits);
    layered_registered_pieces(honest, angles.to_vec(), engine, limits, None)
}

/// **The host pieces a layered program of `honest` registers with its card at `limits`**, one entry a registration: the
/// engine's page-locked buffers (a table row a lane of `honest`'s lanes), its angle tables (`angles`, read in place) and
/// the pieces of the host store `store` names.
fn layered_registered_pieces(
    honest: &tenta_core_types::ModelShape,
    angles: Vec<u64>,
    engine: &EngineShape,
    limits: &EngineLimits,
    store: Option<StreamedCut>,
) -> Vec<u64> {
    let lanes = tenta_pool_runtime::KvRows::of(honest).map_or(1, |rows| rows.lanes().lanes().len());
    engine
        .host_pinned_pieces(limits, lanes)
        .into_iter()
        .chain(angles)
        .chain(host_held_pieces(engine, store, true))
        .collect()
}

/// **[`gemma4_working_parts`] at `limits`** for the program of `(honest, block)`, whose engine shape is `engine`: a tensor
/// group's rank is priced at the limits of the whole model its load plans (`span::gemma4_tensor_placement`). With
/// `scratch_floor` ([`pass_scratch_floor`]) the pass scratch is priced at the floor word: a buffer with a tail
/// (`held::StepTails`) at its floor's bytes, its rows past them a record of `P`.
///
/// # Errors
/// A block that names no sliding and full layers, or a figure past 64 bits.
pub(crate) fn gemma4_parts_at(
    (honest, block, slices, tiled): (
        &tenta_core_types::ModelShape,
        &tenta_execution_artifact::Gemma4Metadata,
        u32,
        &[bool],
    ),
    engine: &EngineShape,
    limits: &EngineLimits,
    scratch_floor: Option<usize>,
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let target = query
        .compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    let at = |rows: usize| {
        crate::dense::gemma4_step_buffer_sizes(honest, block, limits, target, (rows, slices, tiled))
    };
    // the two angle tables are mapped host memory the card reads in place (`dense_layered::AngleTable`)
    let angles = crate::dense::gemma4_angle_table_pieces(block, limits)
        .ok_or(NvidiaRefusal::PlacementUnanswered(LAYERED_UNANSWERED))?;
    layered_parts_at(
        (honest, &at, angles.to_vec()),
        engine,
        limits,
        scratch_floor,
        query,
    )
}

/// **The working set of rank `share` of a Muse Glimmer group** at the limits of the whole model its load plans
/// (`span::muse_glimmer_tensor_placement`), priced as one card's ([`muse_glimmer_working_parts`]) over the rank's pool
/// shape `honest` and its own step buffers (`dense::muse_glimmer::muse_glimmer_step_buffer_sizes` of the share), every
/// buffer at the widest word.
///
/// # Errors
/// A buffer past 64 bits, or a shape that states no key/value rows.
pub(crate) fn muse_glimmer_parts_at(
    (honest, block, share): (
        &tenta_core_types::ModelShape,
        &tenta_execution_artifact::MuseGlimmerMetadata,
        &crate::dense::muse_glimmer::MuseGlimmerShare,
    ),
    engine: &EngineShape,
    limits: &EngineLimits,
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let target = query
        .compute_capability
        .and_then(|capability| crate::engine::target_of_capability(capability).ok());
    let at = |rows: usize| {
        crate::dense::muse_glimmer::muse_glimmer_step_buffer_sizes(
            honest,
            block,
            limits,
            target,
            (rows, Some(share)),
        )
    };
    let angles =
        crate::dense::muse_glimmer::muse_glimmer_angle_table_pieces(block, limits).to_vec();
    layered_parts_at((honest, &at, angles), engine, limits, None, query)
}

/// A layered program's step buffers at a word of the rows it is given (`None` where it prices none).
type StepSizesAt<'a> = &'a dyn Fn(usize) -> Option<Vec<u64>>;

/// Why a layered program's parts are not priced.
const LAYERED_UNANSWERED: &str =
    "the layered block names no sliding and full layers, or its shape no key/value rows";

/// **A layered program's working parts at `limits`** for its honest shape, its step buffers at a word of `rows` rows
/// (`at`) and its angle tables' host pieces (`angles`), whose engine shape is `engine`: the pass scratch at the floor word
/// (a buffer with a tail at its floor's bytes, its rows past them a record of `P`), the runtime's code, the host part
/// (the engine's page-locked buffers, the further lanes' tables, the angle tables and a granted host store's), the card's
/// page tables of what it registers and, beside a manifest, the weights as the build uploads them.
///
/// # Errors
/// Step buffers the program does not price, or a figure past 64 bits.
fn layered_parts_at(
    (honest, at, angles): (&tenta_core_types::ModelShape, StepSizesAt<'_>, Vec<u64>),
    engine: &EngineShape,
    limits: &EngineLimits,
    scratch_floor: Option<usize>,
    query: &NvidiaCardQuery,
) -> NvidiaResult<tenta_pool_runtime::WorkingParts> {
    let unanswered = || NvidiaRefusal::PlacementUnanswered(LAYERED_UNANSWERED);
    let widest = at(limits.max_rows).ok_or_else(unanswered)?;
    let floor = scratch_floor
        .unwrap_or(limits.max_rows)
        .min(limits.max_rows);
    let sizes = crate::engine::held::held_at_the_floor(
        &at(floor).ok_or_else(unanswered)?,
        &widest,
        (floor, limits.max_rows),
        crate::engine::held::TailRule::FloorGranule,
    );
    let mut parts = tenta_pool_runtime::WorkingParts {
        pass_scratch: crate::engine::held::held_allocations(sizes, query.integrated),
        ..tenta_pool_runtime::WorkingParts::default()
    };
    parts.code.extend(
        Some(super::runtime_overhead::runtime_overhead_bytes(
            query.compute_capability,
        ))
        .filter(|bytes| *bytes > 0),
    );
    let lanes = tenta_pool_runtime::KvRows::of(honest).map_or(1, |rows| rows.lanes().lanes().len());
    // the host store a plan grants (role 19, under the one byte budget: the seal takes none outside it) is one chunk read in
    // place, no ring on the card ([`crate::dense::DenseEngine::enable_streaming`])
    let store = query.streamed.filter(|_| query.mode == PoolMode::OneBudget);
    parts.host_held = engine
        .host_pinned_bytes(limits, lanes)
        .saturating_add(gemma4_lane_table_bytes(limits, lanes)?)
        .saturating_add(angles.iter().sum::<u64>())
        .saturating_add(host_held_bytes(engine, store));
    parts.tables.extend(registration_tables(
        layered_registered_pieces(honest, angles, engine, limits, store),
        query.beside.as_ref().map(|beside| beside.plan.as_slice()),
        query.compute_capability,
    ));
    if let Some(beside) = &query.beside {
        parts.device_weights = crate::engine::weights_on_card_bytes(
            &beside.manifest.profile.name,
            &beside.manifest.tensors,
            None,
            query.integrated,
            super::precision::weight_copy_asked(&beside.plan),
        )
        .unwrap_or(0);
    }
    Ok(parts)
}

/// **The weights the card does not hold** (ABI 33): the BF16 embedding table, `vocabulary x hidden x 2` bytes, when
/// the host is asked to keep it (the drafter's room, or `--embedding-in-host on`) and the shape is a hybrid model, the only engine
/// that does; zero otherwise. The shape does not say the table is BF16, so the statement is an upper bound the host
/// holds to the manifest's own embedding (`tenta_serving::placement::host_resident_of_report`).
fn host_resident_embedding_bytes(shape: &ModelShapeRepr, requested: bool) -> u64 {
    if requested && shape.recurrence_present == 1 {
        shape
            .vocabulary
            .saturating_mul(shape.hidden)
            .saturating_mul(2)
    } else {
        0
    }
}

/// The shape record of an engine shape (a tensor rank's or a slice's), as the working-set words read one.
#[cfg(test)]
pub(crate) fn shape_repr_of(engine: &EngineShape) -> ModelShapeRepr {
    let dense = engine.interval == 1 && engine.width == 0;
    ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: engine.layers as u64,
        hidden: u64::from(engine.hidden),
        feed_forward: u64::from(engine.feed_forward),
        query_heads: u64::from(engine.q_heads),
        kv_heads: u64::from(engine.kv_heads),
        head_dim: u64::from(engine.head_dim),
        kv_elements: u64::from(engine.kv_heads * engine.head_dim),
        rotary_dim: engine.rotary_dim as u64,
        rope_base_bits: engine.rope_base.to_bits(),
        epsilon_bits: engine.eps.to_bits(),
        context: 262_144,
        vocabulary: u64::from(engine.vocabulary),
        recurrence_present: u32::from(!dense),
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: u64::from(engine.width),
        recurrence_key_heads: u64::from(engine.key_heads),
        recurrence_value_heads: u64::from(engine.value_heads),
        recurrence_conv_kernel: u64::from(engine.taps),
        recurrence_full_attention_interval: if dense { 0 } else { engine.interval as u64 },
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **What VoxCPM2 refuses of a plan**, by name and before any effect: the exact road (`--precision exact`, a required
/// native prompt-activation entry), since its GPU products take half operands with `f32` sums and its exact road is the
/// CPU oracle (ADR-0050 amendment of 2026-12-18), and a pool outside the one byte budget (`pool-accounting`), since its
/// seats' keys, values and stream records are records of P (ADR-0071).
pub(crate) fn voxcpm2_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<&'static str> {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let exact = plan.iter().any(|entry| {
        entry.role == role::PROMPT_ACTIVATION
            && entry.encoding == Role::NATIVE
            && entry.requirement == Role::REQUIRED
            && entry.parameters == [0; 4]
    });
    if exact {
        return Some(
            "VoxCPM2's GPU products take half operands with f32 sums (ADR-0050 amendment of 2026-12-18): its exact \
             road is the CPU oracle",
        );
    }
    if plan
        .iter()
        .any(|entry| is_e4m3_cache(entry) && entry.requirement == Role::REQUIRED)
    {
        return Some(
            "VoxCPM2's keys and values are half precision: its kernels read no E4M3 cache",
        );
    }
    if !super::precision::one_budget(plan) {
        return Some(
            "VoxCPM2's seats are records of P: its pool runs under the one byte budget (pool-accounting) alone",
        );
    }
    None
}

/// **VoxCPM2's cache falls back to half precision**: an E4M3 cache the plan prefers is answered native, not computed (a
/// required one is refused by [`voxcpm2_plan_refusal`]), so no E4M3 pool reaches its kernels.
pub(crate) fn voxcpm2_cache_falls_back(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    answers: &mut [tenta_device::plugin::repr::PrecisionRoleRepr],
) {
    use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
    for (entry, answer) in plan.iter().zip(answers) {
        if is_e4m3_cache(entry) {
            *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodic_placement_refuses_gdp_even_with_a_forged_interval() {
        let mut shape = ModelShapeRepr::nemochonk_nano();
        assert!(engine_shape(&shape).is_err());
        shape.recurrence_full_attention_interval = 4;
        assert!(engine_shape(&shape).is_err());
    }

    /// **A Gemma 4 pool's tables past its first lane are priced as host memory, nothing for one lane**: E2B's lanes, eight
    /// seats of 2,049 blocks: the shared table's rows of the further lanes (a slack entry a row) and the engine's mirror of
    /// them; one lane prices none, so the working set is what it was. **Mutation.** Price the first lane again, or leave
    /// the mirror out: this fails.
    #[test]
    fn a_gemma4_pools_further_lanes_tables_are_priced() {
        let limits = EngineLimits {
            seats: 8,
            pool_blocks: 0,
            max_blocks: 2049,
            max_rows: 512,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        assert_eq!(gemma4_lane_table_bytes(&limits, 1).expect("priced"), 0);
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .next()
            .expect("E2B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("the rows")
            .lanes()
            .lanes()
            .len();
        assert_eq!(lanes, 3, "E2B's two sliding lanes and its full one");
        // each further lane's row: the window's 2,049 blocks, rounded to the table's whole blocks, and its slack entry
        let shared = 8 * 2 * (2049 + 1) * 4;
        let mirror = 8 * 2 * 2049 * 4;
        assert_eq!(
            gemma4_lane_table_bytes(&limits, lanes).expect("priced"),
            (shared + mirror) as u64
        );
    }

    /// **The staging sets come out of role 19's bytes, and the store keeps the rest**: the sets take as many slots as a
    /// load stages at most (the least of the ring's most, the tier's slots and the window's blocks), the store and the
    /// sets together are the grant, the store keeps a streamed block and its spare, and a grant that holds no set slot
    /// beside them leaves the store whole.
    ///
    /// **Mutation.** Leave the store the whole grant beside the sets, or size a set by the window alone: this fails.
    #[test]
    fn the_staging_sets_are_cut_out_of_the_host_stores_grant() {
        // 8 attention layers of 64 KiB a block (keys and values): a tier slot is 512 KiB, a set slot two layers' 128 KiB
        let (layers, block) = (8_usize, 64_u64 << 10);
        let slot = layers as u64 * block;
        let granted = 200 * slot;
        // the window's 80 blocks are fewer than the tier's 128 slots
        let (store, slots) = store_cut_beside_stage_sets(granted, (layers, block), 128 * slot, 80);
        assert_eq!(slots, 80);
        assert_eq!(store + u64::from(slots) * 2 * block, granted);
        // a tier of 40 slots stages at most 40 blocks a load
        assert_eq!(
            store_cut_beside_stage_sets(granted, (layers, block), 40 * slot, 80).1,
            40
        );
        // a window past the ring's most stages a ring's worth
        assert_eq!(
            store_cut_beside_stage_sets(u64::MAX / 2, (layers, block), u64::MAX / 2, 1 << 20).1,
            STREAM_RING_SLOTS
        );
        // a grant the store bounds: the store keeps a streamed block for every set slot, and its spare
        for blocks in [3, 9, 100] {
            let (store, slots) =
                store_cut_beside_stage_sets(blocks * slot, (layers, block), 1 << 40, 1 << 20);
            let streamed = |store: u64| store / slot - 1;
            assert!(
                slots > 0 && streamed(store) >= u64::from(slots),
                "{blocks}: {} for {slots}",
                streamed(store)
            );
            // one set slot more leaves the store fewer streamed blocks than the sets' slots
            assert!(
                streamed(store - 2 * block) < u64::from(slots) + 1,
                "{blocks}: {slots} is the most"
            );
        }
        assert_eq!(
            store_cut_beside_stage_sets(9 * slot, (layers, block), 1 << 40, 1 << 20),
            (9 * slot - 6 * 2 * block, 6)
        );
        // a grant of two blocks holds no set slot beside the store's
        assert_eq!(
            store_cut_beside_stage_sets(2 * slot, (layers, block), 128 * slot, 80),
            (2 * slot, 0)
        );
    }

    /// **The word prices the engine's own bytes, each allocation in whole pages** (the shared model, ADR-0069 step 7):
    /// the answer is at or past the engine's figure `raw` (the placement ledger's), by less than a page an allocation.
    fn priced_from(word: &WorkingSetRepr, raw: u64) {
        assert!(word.bytes >= raw, "{} under {raw}", word.bytes);
        assert!(
            word.bytes - raw < word.allocations * GRANULE,
            "{} past {raw} over {} allocations",
            word.bytes,
            word.allocations
        );
        assert_eq!(word.bytes % GRANULE, 0);
    }

    fn qwen38() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 64,
            hidden: 5120,
            feed_forward: 17_408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1024,
            rotary_dim: 64,
            rope_base_bits: 10_000_000f32.to_bits(),
            epsilon_bits: 1e-6f32.to_bits(),
            context: 262_144,
            vocabulary: 248_320,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 128,
            recurrence_key_heads: 16,
            recurrence_value_heads: 48,
            recurrence_conv_kernel: 4,
            recurrence_full_attention_interval: 4,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// **The host-resident statement is the BF16 embedding of a hybrid model, and only when asked.**
    #[test]
    fn the_host_resident_weights_are_the_embedding_of_a_hybrid_model_asked_to_keep_it() {
        let hybrid = qwen38();
        assert_eq!(hybrid.recurrence_present, 1);
        assert_eq!(
            host_resident_embedding_bytes(&hybrid, true),
            hybrid.vocabulary * hybrid.hidden * 2
        );
        assert_eq!(host_resident_embedding_bytes(&hybrid, false), 0);
        let mut dense = qwen38();
        dense.recurrence_present = 0;
        assert_eq!(host_resident_embedding_bytes(&dense, true), 0);
    }

    #[test]
    fn a_block_costs_16_positions_of_f16_keys_and_values_in_16_layers() {
        let row = kv_block_bytes(&qwen38(), 1, 1, true).unwrap();
        assert_eq!(row.cache_layers, 16);
        assert_eq!(row.key_bytes_per_block, 1024 * 16 * 2);
        assert_eq!(row.value_bytes_per_block, row.key_bytes_per_block);
        // the hybrid engine's attention layers hold E4M3 codes too: 4 heads x 16 positions x 256 bytes a key pool
        let e4m3 = kv_block_bytes(&qwen38(), 3, 3, true).unwrap();
        assert_eq!(e4m3.cache_layers, 16);
        assert_eq!(e4m3.key_bytes_per_block, 4 * 16 * 256);
        assert_eq!(e4m3.value_bytes_per_block, e4m3.key_bytes_per_block);
    }

    fn bielik() -> ModelShapeRepr {
        ModelShapeRepr {
            layers: 40,
            hidden: 4096,
            feed_forward: 11_264,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            kv_elements: 1024,
            rotary_dim: 128,
            vocabulary: 32_128,
            recurrence_present: 0,
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            ..qwen38()
        }
    }

    #[test]
    fn an_e4m3_block_is_a_dense_models_pair_of_code_planes() {
        let row = kv_block_bytes(&bielik(), 3, 3, true).unwrap();
        assert_eq!(row.cache_layers, 40);
        // 8 key heads x 16 positions x 128 codes (the layer's scales are the launch's)
        assert_eq!(row.key_bytes_per_block, 8 * 16 * 128);
        assert_eq!(row.value_bytes_per_block, row.key_bytes_per_block);
        let half = kv_block_bytes(&bielik(), 1, 1, true).unwrap();
        assert!(row.key_bytes_per_block * 100 < half.key_bytes_per_block * 52);
        // only the pair
        assert!(kv_block_bytes(&bielik(), 3, 1, true).is_err());
        assert!(kv_block_bytes(&bielik(), 1, 3, true).is_err());
        let pairs = cache_encodings().pairs;
        assert_ne!(pairs & 1, 0);
        assert_ne!(pairs & (1 << 8), 0);
        assert_eq!(pairs & !(1 | 1 << 8), 0);
    }

    /// **The engine's pass follows the host's chunk** on a card with room: the packed rows are a floor under the
    /// chunk, so 256-row chunks give a 512-row pass and 512- or 1,024-row chunks give their own width.
    #[test]
    fn the_hybrid_pass_on_a_wide_card_is_the_hosts_chunk_when_that_is_wider() {
        let hybrid = engine_shape(&qwen38()).unwrap();
        let rows = packed_prompt_rows(&hybrid, Some(128 << 30), None, 1);
        for (chunk, expected) in [(256, 512), (512, 512), (768, 768), (1024, 1024)] {
            let limits = engine_limits_rows(8, 4096, chunk, rows, None).unwrap();
            assert_eq!(limits.max_rows, expected, "chunk {chunk}");
        }
        let rows = packed_prompt_rows(&hybrid, Some(24 << 30), None, 1);
        assert_eq!(
            engine_limits_rows(8, 4096, 256, rows, None)
                .unwrap()
                .max_rows,
            256
        );
    }

    fn qwen35(
        layers: u64,
        hidden: u64,
        feed_forward: u64,
        query_heads: u64,
        kv_heads: u64,
        value_heads: u64,
    ) -> ModelShapeRepr {
        ModelShapeRepr {
            layers,
            hidden,
            feed_forward,
            query_heads,
            kv_heads,
            kv_elements: kv_heads * 256,
            recurrence_value_heads: value_heads,
            ..qwen38()
        }
    }

    /// Qwen3.5 0.8B and 4B as their Q4_K_M files declare them.
    fn qwen35_08b() -> ModelShapeRepr {
        qwen35(24, 1024, 3584, 8, 2, 16)
    }

    fn qwen35_4b() -> ModelShapeRepr {
        qwen35(32, 2560, 9216, 16, 4, 32)
    }

    /// **The wide pass is a pure function of the shape and the card**: on an sm_86 card of 24 GiB the 0.8B (213 MB more
    /// working set) takes 1,024 rows (call and pass), the 4B (486 MB) and the 27B (986 MB), over the sixty-fourth of the card,
    /// keep the floor; the GB10 (sm_121a) and an unknown architecture take no wide pass; a dense shape takes none; seats and
    /// positions never enter. The start line's rule names the figures.
    #[test]
    fn the_wide_pass_is_chosen_by_the_shape_and_the_card_and_the_gb10_keeps_one_chunk_a_call() {
        let card = Some(24u64 << 30);
        let sm86 = Some((8, 6));
        for (name, shape, rows) in [
            ("0.8B", qwen35_08b(), 1024),
            ("4B", qwen35_4b(), 0),
            ("27B", qwen38(), 0),
        ] {
            assert_eq!(prefill_call_rows(&shape, card, sm86, 1), rows, "{name}");
            let pass = hybrid_packed_rows(&engine_shape(&shape).unwrap(), card, sm86, 1);
            assert_eq!(pass, if rows > 0 { rows } else { 256 }, "{name} pass");
            assert!(
                prefill_call_rule(&shape, card, sm86, 1).starts_with("pass_rule="),
                "{name}"
            );
        }
        for other in [Some((12, 1)), Some((8, 9)), Some((9, 0)), None] {
            assert_eq!(
                prefill_call_rows(&qwen35_08b(), card, other, 1),
                0,
                "{other:?}"
            );
        }
        assert_eq!(prefill_call_rows(&qwen35_08b(), None, sm86, 1), 0);
        assert_eq!(
            packed_pass_rows(&qwen38(), Some(128 << 30), Some((12, 1)), 1),
            512
        );
        let mut dense = qwen35_08b();
        dense.recurrence_present = 0;
        assert_eq!(prefill_call_rows(&dense, card, sm86, 1), 0);
        assert_eq!(wide_pass_ceiling(sm86), 1024);
        assert_eq!(wide_pass_ceiling(Some((12, 1))), 0);
        // a pass this wide is charged: the 0.8B's working set grows with it
        let wide = working_set(&qwen35_08b(), 8, 4096, 256, card, sm86, false)
            .unwrap()
            .bytes;
        let floor = working_set(&qwen35_08b(), 8, 4096, 256, card, None, false)
            .unwrap()
            .bytes;
        assert!(wide > floor);
        // the 27B at the floor: the same bytes with or without the architecture, less the architecture's runtime overhead
        // and its measured graphs in place of the estimate, within the working set's rounding
        let engine = engine_shape(&qwen38()).expect("the engine's shape");
        let measured = working_set(&qwen38(), 8, 4096, 256, card, sm86, false)
            .unwrap()
            .bytes
            - super::super::runtime_overhead::runtime_overhead_bytes(sm86)
            + engine.graph_bytes()
            - engine.graph_bytes_on(
                Some(crate::kernel::Target::Sm86),
                crate::engine::GraphWeights::KQuant,
            );
        let estimated = working_set(&qwen38(), 8, 4096, 256, card, None, false)
            .unwrap()
            .bytes;
        assert!(
            measured.abs_diff(estimated) < GRANULE,
            "{measured} against {estimated}"
        );
    }

    /// **The Stream engine packs its calls on one sm_86 card by its table row**: a `qwen4-exp` shape takes the row's
    /// 1,024-row call whatever its working set (the call's chunks run in the engine's own passes), a group of ranks, the
    /// GB10, another architecture and an unknown card keep one chunk a call, and the start line names the rule.
    /// **Mutation.** Read the hybrid shape cost for a stream shape, or drop the one-card condition: this fails.
    #[test]
    fn the_stream_engine_packs_its_calls_on_one_sm86_card_by_its_row() {
        let card = Some(24u64 << 30);
        let sm86 = Some((8, 6));
        let mut stream = qwen38();
        stream.stream.stream_present = 1;
        assert_eq!(prefill_call_rows(&qwen38(), card, sm86, 1), 0);
        assert_eq!(prefill_call_rows(&stream, card, sm86, 1), 1024);
        assert_eq!(
            prefill_call_rule(&stream, card, sm86, 1),
            "pass_rule=stream-packed-call prefill_call_rows=1024"
        );
        assert_eq!(prefill_call_rows(&stream, card, sm86, 2), 0);
        assert_eq!(prefill_call_rows(&stream, None, sm86, 1), 0);
        for other in [Some((12, 1)), Some((8, 9)), None] {
            assert_eq!(prefill_call_rows(&stream, card, other, 1), 0, "{other:?}");
        }
        assert_eq!(
            prefill_call_rule(&stream, card, sm86, 2),
            "pass_rule=one-chunk-a-call-stream prefill_call_rows=0"
        );
    }

    /// **A tensor group is admitted by the bytes one rank adds**: the 27B adds 986 MB to one card at 1,024 rows, over the
    /// sixty-fourth of the card, and a rank of a group of four adds a fraction of that, so the group takes the wide pass
    /// where the one card does not. The rule reads the shape, the rank count and the card, never seats or batch.
    #[test]
    fn a_tensor_group_takes_the_wide_pass_by_the_bytes_one_rank_adds() {
        let card = Some(24u64 << 30);
        let sm86 = Some((8, 6));
        let engine = engine_shape(&qwen38()).unwrap();
        let entry = wide_pass_of(sm86).unwrap();
        let one = wide_pass_added_bytes(&engine, entry, 1).unwrap();
        let two = wide_pass_added_bytes(&engine, entry, 2).unwrap();
        let four = wide_pass_added_bytes(&engine, entry, 4).unwrap();
        assert!(four < two && two < one);
        assert_eq!(prefill_call_rows(&qwen38(), card, sm86, 1), 0);
        for ranks in [2, 4] {
            assert_eq!(prefill_call_rows(&qwen38(), card, sm86, ranks), 1024);
            assert_eq!(packed_pass_rows(&qwen38(), card, sm86, ranks), 1024);
        }
        // a card that is not the 3090's does not take it, and a pass that does not fit a rank's fraction stays at the floor
        assert_eq!(prefill_call_rows(&qwen38(), Some(8 << 30), sm86, 4), 0);
        assert_eq!(prefill_call_rows(&qwen38(), card, Some((12, 1)), 4), 0);
    }

    /// A hybrid engine takes the floor except on a card with room for 512 rows (the 128 GiB GB10), a dense engine the wide pass unless it
    /// would add more than an eighth of the card; the working set the words answer follows it and stays monotonic in
    /// seats (what `fit_slots` bisects over), on every card size.
    #[test]
    fn the_packed_pass_is_one_function_of_the_shape_and_the_card() {
        let hybrid = engine_shape(&qwen38()).unwrap();
        for total in [None, Some(8 << 30), Some(24 << 30), Some(128 << 30)] {
            let expected = if total == Some(128 << 30) { 512 } else { 256 };
            assert_eq!(
                packed_prompt_rows(&hybrid, total, None, 1),
                expected,
                "{total:?}"
            );
            let mut last = 0;
            for seats in 1..=128u64 {
                let bytes = working_set(&qwen38(), seats, 2048, 256, total, None, false)
                    .unwrap()
                    .bytes;
                assert!(bytes >= last, "seats {seats}: {bytes} after {last}");
                last = bytes;
            }
        }
        // the answer with a plan's state width follows the same rows
        let wide = |state| {
            working_set_in(
                &qwen38(),
                8,
                2048,
                256,
                state,
                None,
                Some(24 << 30),
                None,
                false,
            )
            .unwrap()
        };
        let rows = engine_limits_rows(8, 2048, 256, 256, None).unwrap();
        priced_from(
            &wide(2),
            engine_shape(&qwen38()).unwrap().working_bytes_in(&rows, 2),
        );
        assert!(wide(2).bytes < wide(4).bytes);
    }

    /// **The working set stops growing with the id range once the state pool is full** (ADR-0067 group 38): Qwen 3.8 27B on a
    /// 24 GiB card holds the pages one 8 GiB budget holds, so 512 and 1,024 ids differ by the per-id tables alone, and
    /// below the pool the working set still grows with the seats.
    ///
    /// **Mutation.** Skip `with_state_pool` in `working_set_in`: the difference is gigabytes.
    #[test]
    fn the_working_set_does_not_grow_with_the_id_range_past_the_state_pool() {
        let engine = engine_shape(&qwen38()).unwrap();
        let pages = (STATE_POOL_BYTES_FLOOR / engine.seat_state_bytes()) as u64;
        assert!(pages > 16 && pages < 512, "{pages} pages");
        let at = |seats| {
            working_set_in(
                &qwen38(),
                seats,
                2048,
                256,
                4,
                None,
                Some(24 << 30),
                None,
                false,
            )
            .unwrap()
            .bytes
        };
        let growth = at(1024) - at(512);
        assert!(
            growth < 16 * 1024 * 1024,
            "{growth} bytes for 512 more ids past a pool of {pages} pages"
        );
        assert!(
            at(8) < at(pages),
            "below the pool the seats still add their state"
        );
        let page = engine.seat_state_bytes();
        assert!(
            at(pages) - at(8) >= (pages - 8) * page,
            "each page up to the pool is charged"
        );
    }

    /// **The seat records state a seat's state page, and its verify lane only once the lanes are records of `P`**
    /// (`Pricing::seat_records`, ruling 3, `engine::VERIFY_LANES_ARE_RECORDS` off): on the 27B the state page is the
    /// engine's 158,859,264 B (48 delta layers of a 3,145,728 B `f32` state and a 163,840 B window of all 4 taps), the
    /// figure the one-budget page maps count a seat by (`seat_state_bytes_in`, `snapshot_page_bytes`'s sum); with the
    /// switch on the lane is a copy of it in whole granules (159,383,552 B); off, no verify record.
    #[test]
    fn the_seat_records_state_the_page_and_the_lane_once_the_lanes_are_records() {
        let engine = engine_shape(&qwen38()).unwrap();
        let on = seat_records_of(&qwen38(), 4, true).expect("a hybrid model's records");
        assert_eq!(on.state, 158_859_264);
        assert_eq!(on.state, engine.seat_state_bytes_in(4));
        assert_eq!(on.state, 48 * (3_145_728 + 163_840));
        assert_eq!(
            on.verify,
            crate::engine::verify_lane_record_bytes(&engine, 4)
        );
        assert_eq!(
            on.verify, 159_383_552,
            "the lane: a copy of the state in whole granules"
        );
        assert_eq!(on.of(true), on.state + on.verify);
        let off = seat_records_of(&qwen38(), 4, false).expect("a hybrid model's records");
        assert_eq!(off.state, on.state);
        assert_eq!(off.verify, 0, "the lanes are the seal's allocation");
        assert_eq!(off.of(true), off.state);
        assert_eq!(
            one_budget_seat_records(&qwen38(), 4),
            Some(if crate::engine::VERIFY_LANES_ARE_RECORDS {
                on
            } else {
                off
            })
        );
        // the pricing's answer is the `f32` figure, the widest the engine stores; the default f16 page is the half state
        assert_eq!(
            tenta_pool_runtime::Pricing::seat_records(&NvidiaPricing, &qwen38()),
            one_budget_seat_records(&qwen38(), SEAT_RECORD_STATE_VALUE_BYTES)
        );
        assert_eq!(seat_record_bytes(&qwen38(), false), Some(158_859_264));
        assert_eq!(
            seat_record_bytes(&qwen38(), true),
            Some(if crate::engine::VERIFY_LANES_ARE_RECORDS {
                158_859_264 + 159_383_552
            } else {
                158_859_264
            })
        );
        assert_eq!(
            one_budget_seat_records(&qwen38(), 2).map(|records| records.state),
            Some(48 * (1_572_864 + 163_840)),
            "f16: the state halves, the window stays f32"
        );
        // a model with no recurrence states none
        let mut dense = qwen38();
        dense.recurrence_present = 0;
        assert_eq!(seat_record_bytes(&dense, true), None);
    }

    /// **A tensor group's rank states its own page** (the key and value heads its share holds of every delta layer, the
    /// engine's figure of the rank's shape: under the whole page, the ranks together at least it, since a share may hold
    /// heads another rank holds too); **a drafter adds nothing to the target's seat records**: its ring is
    /// a record of the drafter's plan (`dflash_ring_record_bytes`), which the host charges beside them
    /// (`planned_drafter_seat_ring`), so the target's records read the same with or without one.
    #[test]
    fn a_ranks_seat_records_are_its_share_and_a_drafter_adds_none() {
        let whole = engine_shape(&qwen38()).unwrap();
        let state = seat_record_bytes(&qwen38(), false).unwrap();
        for ranks in [2_usize, 4] {
            let shapes = crate::tp::rank_shapes(&whole, ranks).expect("the 27B divides");
            let mut sum = 0;
            for rank in &shapes {
                let records =
                    seat_record_bytes(&shape_repr_of(rank), false).expect("a rank's page");
                assert_eq!(records, rank.seat_state_bytes_in(4), "{ranks} ranks");
                assert!(
                    records < state,
                    "{ranks} ranks: a share under the whole page"
                );
                sum += records;
            }
            assert!(
                sum >= state,
                "{ranks} ranks: the shares hold the whole page"
            );
        }
        // the target's shape is all the records read: a drafter's attach moves none of them
        assert_eq!(
            tenta_pool_runtime::Pricing::seat_records(&NvidiaPricing, &qwen38()),
            one_budget_seat_records(&qwen38(), 4)
        );
    }

    /// **The working-set words charge the verify lanes asked for**: none asked is every seat's lane (the answer before
    /// the `verify-lanes` role), zero lanes drops the lanes and the saved sets, eight lanes charges eight, and a count
    /// past the seats is the seats'.
    #[test]
    fn the_working_set_charges_the_verify_lanes_asked_for() {
        let engine = engine_shape(&qwen38()).unwrap();
        let card = Some(24 << 30);
        let bytes = |lanes| {
            working_set_in(&qwen38(), 10, 2048, 256, 4, lanes, card, None, false)
                .unwrap()
                .bytes
        };
        let charged = |lanes| crate::engine::verify_bytes(&engine, lanes, 256, 4);
        assert_eq!(bytes(None), bytes(Some(10)));
        assert_eq!(bytes(Some(99)), bytes(Some(10)));
        for lanes in [0_usize, 8] {
            let saved = bytes(None) - bytes(Some(lanes as u64));
            let exact = charged(10) - charged(lanes);
            assert!(
                saved.abs_diff(exact) < GRANULE,
                "{lanes}: {saved} against {exact}"
            );
        }
        assert_eq!(
            engine_limits_rows(10, 2048, 256, 256, Some(0))
                .unwrap()
                .verify_lanes,
            0
        );
        assert_eq!(
            engine_limits_rows(40, 2048, 256, 256, None)
                .unwrap()
                .verify_lanes,
            32
        );
    }

    /// **The word, the ledger and the engine price one working set**: the working-set word and the placement ledger of
    /// the same limits answer the same bytes at every width the state is stored in and every lane count, so the figure the
    /// host fits slots with is the one the placement line reports afterwards.
    /// **Mutation caught:** a ledger that prices the state in `f32` whatever the engine stores.
    #[test]
    fn the_working_set_word_and_the_ledger_price_the_same_bytes() {
        let shape = qwen38();
        let engine = engine_shape(&shape).unwrap();
        let card = Some(24 << 30);
        for value_bytes in [2_u32, 4] {
            for lanes in [None, Some(0), Some(8)] {
                let word =
                    working_set_in(&shape, 10, 2048, 256, value_bytes, lanes, card, None, false)
                        .unwrap();
                let limits = working_limits(&engine, (10, 2048, 256), lanes, card, None).unwrap();
                let ledger = crate::plugin::seats::placement_ledger_in(
                    &engine,
                    &limits,
                    0,
                    0,
                    0,
                    false,
                    value_bytes,
                )
                .unwrap();
                priced_from(&word, ledger.working);
            }
        }
    }

    /// **A seat costs its state page, its verify lane and its table row; the rest is fixed**: below the pool and the lane
    /// bound, one more seat adds `seat_state_bytes_in` of the stored width, a lane of that width where lanes are asked and
    /// four bytes a block of the window, whatever the width; a seat that asks no lane adds no lane.
    /// **Mutation caught:** a seat priced at the `f32` page when the state is stored in two bytes, or a lane left out.
    #[test]
    fn a_seat_adds_its_page_its_lane_and_its_table_row() {
        let shape = qwen38();
        let engine = engine_shape(&shape).unwrap();
        let card = Some(24 << 30);
        let blocks = 2048 / u64::from(CUDA_POOL_BLOCK_POSITIONS);
        for value_bytes in [2_u32, 4] {
            for lanes in [None, Some(0)] {
                let at = |seats| {
                    working_set_in(
                        &shape,
                        seats,
                        2048,
                        256,
                        value_bytes,
                        lanes,
                        card,
                        None,
                        false,
                    )
                    .unwrap()
                    .bytes
                };
                let lane = if lanes.is_none() {
                    crate::engine::verify_bytes(&engine, 11, 256, value_bytes)
                        - crate::engine::verify_bytes(&engine, 10, 256, value_bytes)
                } else {
                    0
                };
                let expected = engine.seat_state_bytes_in(value_bytes) + lane + 4 * blocks;
                let observed = at(11) - at(10);
                assert!(
                    observed.abs_diff(expected) < GRANULE,
                    "{value_bytes} bytes a value, lanes {lanes:?}: {observed} against {expected}"
                );
            }
        }
    }

    /// Where NVML answers the free figure, the report keeps back the live headroom and not the stock one (a machine
    /// without a card or without NVML skips).
    #[cfg(windows)]
    #[test]
    fn a_live_free_figure_keeps_the_live_headroom_back() {
        let Ok(driver) = crate::driver::Driver::load() else {
            return;
        };
        if driver.device_count().unwrap_or(0) == 0 {
            return;
        }
        let Ok(card) = driver.open(0) else {
            return; // another test holds the card (one GPU process at a time)
        };
        let facts = CardFacts::of_card(&card);
        let live = live_free(&facts).is_some();
        let report = report(&facts).unwrap();
        let expected = if live {
            DRIVER_HEADROOM_LIVE
        } else {
            DRIVER_HEADROOM
        };
        assert_eq!(report.driver_headroom, expected.min(facts.total_memory));
    }

    #[test]
    fn the_working_set_grows_with_seats_and_rows() {
        let one = working_set(&qwen38(), 1, 4096, 256, None, None, false).unwrap();
        let eight = working_set(&qwen38(), 8, 4096, 256, None, None, false).unwrap();
        assert!(eight.bytes > one.bytes);
        // 48 recurrent layers x (48 x 128 x 128 + 4 x 10240) x 4 bytes a seat.
        let per_seat = 48 * (48 * 128 * 128 + 4 * 10_240) * 4;
        assert!(eight.bytes - one.bytes >= 7 * per_seat);
        assert_eq!(one.bytes % 4096, 0);
    }

    /// Whisper base as the placement words receive it: twelve layers (six and six), no rotary, no recurrence.
    fn whisper_base() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 12,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 8,
            kv_heads: 8,
            head_dim: 64,
            kv_elements: 512,
            rotary_dim: 0,
            rope_base_bits: 0,
            epsilon_bits: 1e-5f32.to_bits(),
            context: 448,
            vocabulary: 51_865,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// **A hybrid model's working set carries the image buffers a tower attachment allocates** (`Engine::prepare_images`): the
    /// rows of one pass in half precision, three ids, the shifted position and the map a row. The charge lands in
    /// `EngineShape::working_bytes`, so the working-set word, the workspace plan's room and the seat ledger all carry it; a
    /// dense model and the tower itself carry none.
    ///
    /// **Mutation.** Drop `image_buffer_bytes` from `working_bytes`: the working set loses `(2 * hidden + 20) * max_rows`.
    #[test]
    fn the_working_set_of_a_hybrid_model_carries_the_image_buffers() {
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("a hybrid shape");
        let limits = engine_limits_rows(2, 4096, 256, PACKED_PROMPT_ROWS, None).unwrap();
        let images = engine.image_buffer_bytes(&limits);
        assert_eq!(images, (2 * 5120 + 20) * limits.max_rows as u64);
        assert!(
            images > 0 && images < (16 << 20),
            "about 10 MB at 1,024 rows: {images}"
        );
        // more rows, more buffers: the difference of two row counts is exactly the buffers' difference
        let wider = engine_limits_rows(2, 4096, 256, 2 * PACKED_PROMPT_ROWS, None).unwrap();
        assert_eq!(
            engine.image_buffer_bytes(&wider) - images,
            (2 * 5120 + 20) * (wider.max_rows - limits.max_rows) as u64
        );
        // the word's answer is the engine's working bytes for the limits it cuts (which include them), to the granule
        let rows = packed_prompt_rows(&engine, None, None, 1);
        let cut = engine_limits_rows(2, 4096, 256, rows, None).unwrap();
        let set = working_set(&shape, 2, 4096, 256, None, None, false).unwrap();
        let bytes = engine.working_bytes_in(&cut, 4);
        priced_from(&set, bytes);
        assert!(bytes >= engine.image_buffer_bytes(&cut));
        // a dense shape and the tower carry none
        let mut dense = shape;
        dense.rotary_dim = dense.head_dim;
        dense.recurrence_present = 0;
        dense.recurrence_state = 0;
        dense.recurrence_key_heads = 0;
        dense.recurrence_value_heads = 0;
        dense.recurrence_conv_kernel = 0;
        dense.recurrence_full_attention_interval = 0;
        let dense_engine = engine_shape(&dense).expect("a dense shape");
        assert_eq!(dense_engine.image_buffer_bytes(&limits), 0);
        assert_eq!(
            engine_shape(&vision_tower())
                .unwrap()
                .image_buffer_bytes(&limits),
            0
        );
    }

    /// The Qwen3-VL vision tower as the placement words receive it (`VisionMetadata::model_shape`): 27 blocks of 16 heads of
    /// 72, no rotary, no recurrence, windows of up to 16,384 patches and rows of 5,120.
    fn vision_tower() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 27,
            hidden: 1152,
            feed_forward: 4304,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 72,
            kv_elements: 1152,
            rotary_dim: 0,
            rope_base_bits: 0,
            epsilon_bits: 1e-6f32.to_bits(),
            context: 16_384,
            vocabulary: 5120,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// The vision block of a tower of `hidden` wide rows, `heads` heads and `feed_forward`, 27 blocks deep, over windows of
    /// up to 16,384 patches.
    fn tower_block(
        (hidden, heads, feed_forward): (u32, u32, u32),
        (blocks, projection): (u32, u32),
    ) -> tenta_execution_artifact::VisionMetadata {
        tenta_execution_artifact::VisionMetadata {
            hidden,
            heads,
            feed_forward,
            blocks,
            channels: 3,
            patch_size: 16,
            position_side: 48,
            spatial_merge: 2,
            projection,
            min_rows: 8,
            max_rows: 4096,
            epsilon_bits: 1e-6_f32.to_bits(),
            rope_theta_bits: 10_000_f32.to_bits(),
            image_mean_bits: [0.5_f32.to_bits(); 3],
            image_std_bits: [0.5_f32.to_bits(); 3],
        }
    }

    /// **A tower is priced by its own block, whatever its widths resemble**: the buffers of its largest window as step
    /// buffers and its half-precision weights, no graph, no code and no host memory. The 0.8B's feed-forward is four times
    /// its width, as Whisper's is, and a shape rule took it for Whisper: a start's price was 63 MB short of what the card
    /// held. The figures are what two starts on the GB10 measured (`measured_device_bytes`), their region pools among them.
    ///
    /// **Mutation.** Leave a buffer out of either list, or keep the stored length of a matrix: this fails.
    #[test]
    fn a_vision_tower_is_priced_by_its_own_block() {
        let priced = |block: &tenta_execution_artifact::VisionMetadata, integrated| {
            let parts = tower_working_parts(block, integrated).expect("a price");
            assert!(parts.graphs.is_empty() && parts.code.is_empty() && parts.host_held == 0);
            (parts.device_weights, parts.pass_scratch.iter().sum::<u64>())
        };
        // the 27B's: 931 MB of `BF16` in the file, and the 0.8B's
        let large = tower_block((1152, 16, 4304), (27, 5120));
        let small = tower_block((768, 12, 3072), (12, 1024));
        let window = |block: &tenta_execution_artifact::VisionMetadata| {
            crate::vision::NvidiaVisionShape::of(block)
                .expect("a geometry")
                .scratch_bytes(16_384)
        };
        for block in [&large, &small] {
            for integrated in [false, true] {
                let (weights, steps) = priced(block, integrated);
                let own = window(block);
                assert!(
                    steps >= own && steps < own + (12 << 21),
                    "{steps} beside {own}"
                );
                assert!(weights > 0);
            }
        }
        let pool = |projection: u64| (2 * 4096 * projection * 2).next_multiple_of(64 << 10);
        assert_eq!(
            priced(&large, true).0 + priced(&large, true).1 + pool(5120),
            1_423_638_528
        );
        assert_eq!(
            priced(&small, true).0 + priced(&small, true).1 + pool(1024),
            517_668_864
        );
        // a merge this tower does not read is refused by name
        let mut other = large;
        other.spatial_merge = 4;
        assert!(tower_working_parts(&other, true).is_err());
    }

    /// **The profile says what a tower is, never the shape**: Whisper's profile and a decoder's are none.
    #[test]
    fn a_tower_is_recognised_by_its_profile() {
        use crate::plugin::model_load::{NVIDIA_VISION_PROFILE, NVIDIA_WHISPER_PROFILE, is_tower};
        assert!(is_tower(NVIDIA_VISION_PROFILE));
        assert!(!is_tower(NVIDIA_WHISPER_PROFILE) && !is_tower("amd-qwen38-mixed"));
    }

    /// **A speech shape is sized as a dense model plus its encoder and rows**, and only a speech shape is.
    ///
    /// **Mutation.** Drop `is_speech` from the dense engine's rotary check: the placement words refuse Whisper; drop the
    /// surcharge: the working set loses the encoder's window buffers and the logits of every row.
    #[test]
    fn a_speech_shape_is_sized_as_a_dense_model_plus_its_encoder() {
        let shape = whisper_base();
        assert!(is_speech(&shape));
        assert!(engine_shape(&shape).expect("a placement shape").is_dense());
        let limits = engine_limits_rows(2, 448, 64, PACKED_PROMPT_ROWS, None).unwrap();
        let extra = speech_extra_bytes(&shape, &limits);
        // 1,024 rows of 51,872 f32 logits alone are 212 MB
        assert!(
            extra > 1024 * 51_872 * 4,
            "the logits of every row: {extra}"
        );
        let with = working_set(&shape, 2, 448, 64, None, None, false).unwrap();
        let mut dense = shape;
        dense.rotary_dim = dense.head_dim;
        let without = working_set(&dense, 2, 448, 64, None, None, false).unwrap();
        assert!(with.bytes >= without.bytes + extra - 4096);
        // one pool block costs the layers' keys and values: 12 layers of 512 values, 16 positions, two bytes
        assert_eq!(
            kv_block_bytes(&shape, 1, 1, true)
                .unwrap()
                .key_bytes_per_block,
            512 * 16 * 2
        );
        assert_eq!(speech_extra_bytes(&qwen38(), &limits), 0);
        assert!(!is_speech(&qwen38()));
    }

    #[test]
    fn a_dense_shape_is_not_answered() {
        let mut shape = qwen38();
        shape.recurrence_present = 0;
        assert!(working_set(&shape, 1, 1024, 256, None, None, false).is_err());
    }

    /// **The step buffers are priced by the card's own allocation granule**: a card that shares the host's memory
    /// rounds a buffer of 2 MiB or more to 64 KiB where a discrete card rounds to 2 MiB, so the same shape and limits
    /// price the pass scratch and the working set less there, by under 2 MiB a buffer, and nothing else of the answer
    /// moves.
    ///
    /// **Mutation caught:** the flag dropped in `working_set`, `working_set_in`, `working_set_in_mode` or before
    /// `held_bytes`, or a discrete card's figure moved. The three production call sites that read the card's flag
    /// (the pricing word, the workspace plan, the working-set word) are held by the card test, not here.
    #[test]
    fn an_integrated_cards_step_buffers_are_priced_by_its_own_granule() {
        let shape = qwen38();
        let at = |integrated| {
            working_set_in_mode(
                PoolMode::OneBudget,
                &shape,
                (128, shape.context, 256),
                4,
                Some(0),
                Some(24 << 30),
                Some((8, 9)),
                None,
                integrated,
            )
            .expect("a working set")
        };
        let (discrete, integrated) = (at(false), at(true));
        let saved = discrete.pass_scratch_bytes - integrated.pass_scratch_bytes;
        assert!(saved > 0, "the two granules price alike");
        // under 2 MiB a step buffer, and the hybrid engine makes under a hundred of them
        assert!(saved < 100 * (2 << 20), "{saved}");
        assert_eq!(saved % (64 << 10), 0);
        assert_eq!(discrete.bytes - integrated.bytes, saved);
        assert_eq!(discrete.graph_bytes, integrated.graph_bytes);
        assert_eq!(discrete.host_held_bytes, integrated.host_held_bytes);
        // the group 18 road (`working_set`, then `working_set_in`) carries the flag too
        let word = |integrated| {
            working_set(
                &shape,
                8,
                4096,
                256,
                Some(24 << 30),
                Some((8, 9)),
                integrated,
            )
            .expect("a working set")
        };
        let (discrete, integrated) = (word(false), word(true));
        assert!(integrated.pass_scratch_bytes < discrete.pass_scratch_bytes);
        assert_eq!(
            discrete.bytes - integrated.bytes,
            discrete.pass_scratch_bytes - integrated.pass_scratch_bytes
        );
        // the discrete card's figure is the one it was: the step buffers, the verify lanes and the image rows
        // (1,922,569,216 B, the image rows' one allocation now in whole pages, 3,072 B more), beside the eight seats'
        // state and window pages (48 recurrent layers of 3,145,728 + 163,840 B a page), which the shared model
        // attributes to the pass scratch
        assert_eq!(
            discrete.pass_scratch_bytes,
            1_922_569_216 + 3_072 + 8 * 48 * (3_145_728 + 163_840)
        );
    }

    /// **Under one budget the verify lanes are priced, at the plan's count and never the seats'** (the 4090's default
    /// 27B start was refused after its load, 1.9 GB past its ceiling: the seal allocates the lanes beside the pool and the
    /// one-budget figure had left them out as records). The plan's 8 lanes cost the same at one id and at 1,024, more than
    /// a GB on the 27B (1,107,296,256 B measured on the 3090), and no `verify-lanes` entry prices every lane the seal can
    /// allocate. **Mutation.** Leave the lanes out of the one-budget figure, or cut them by the seats: this fails.
    #[test]
    fn under_one_budget_the_verify_lanes_are_priced_at_the_plans_count() {
        let shape = qwen38();
        let at = |lanes, seats| {
            working_set_in_mode(
                PoolMode::OneBudget,
                &shape,
                (seats, shape.context, 256),
                4,
                lanes,
                Some(24 << 30),
                Some((8, 9)),
                None,
                false,
            )
            .expect("a working set")
            .bytes
        };
        let eight = at(Some(8), 1) - at(Some(0), 1);
        assert!(
            eight > 1 << 30,
            "8 lanes of the 27B priced at {eight} bytes"
        );
        assert_eq!(
            at(Some(8), 1_024) - at(Some(0), 1_024),
            eight,
            "the lanes cost no more at 1,024 ids"
        );
        // a lane past the eighth costs one lane's window and state (the saved rows are the pass's, priced once)
        let lane = at(Some(9), 1) - at(Some(8), 1);
        assert!(
            (at(None, 1) - at(Some(8), 1)).abs_diff(24 * lane)
                < 24 * crate::engine::ALLOCATION_GRANULE,
            "no entry prices the 32 lanes the seal can allocate"
        );
        assert_eq!(
            one_budget_verify_lanes(Some(500)),
            crate::engine::VERIFY_LANES
        );
    }

    /// **A floor ring's records are cut to what `P` affords by its row groups, on sm_89 as on sm_86** (the 4090, sm_89, 27B
    /// Q4_K_M with DFlash 2 at defaults, `P` 1,526,165,401 B: `affordable=1037041664`, and every ring refused: its window's
    /// longest row is 512 splits of 512 positions, against sm_86's 48 of 8,192, so a ring's records of 256 part rows took
    /// 3.3 GB): the floor ring (one split of the longest row) of the cut's 256 part rows passes that `affordable` on sm_89
    /// and fits on sm_86; halved to 64 part rows it fits on sm_89 too, the rings themselves under 70 MB on both.
    /// **Mutation.** Size the records by the window's splits at every part row count: this fails.
    #[test]
    fn a_floor_ring_fits_the_4090s_p_once_its_row_groups_are_halved() {
        const AFFORDABLE: u64 = 1_037_041_664;
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("an engine");
        let limits = working_limits(
            &engine,
            (1_024, shape.context, 256),
            Some(8),
            Some(24 << 30),
            Some((8, 9)),
        )
        .expect("limits");
        let window = u32::try_from(limits.max_blocks).expect("blocks") * CUDA_POOL_BLOCK_POSITIONS;
        let floor = |target| {
            crate::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split(
                target,
                engine.kv_heads,
                window,
            ) / CUDA_POOL_BLOCK_POSITIONS
        };
        let ring = |target, part_rows| {
            crate::engine::streamed_device_bytes(
                &engine,
                &limits,
                (target, false),
                (floor(target), part_rows),
            )
        };
        let (sm86, sm89) = (crate::kernel::Target::Sm86, crate::kernel::Target::Sm89);
        assert!(
            ring(sm89, 256) > AFFORDABLE,
            "{} at 256 part rows",
            ring(sm89, 256)
        );
        assert!(ring(sm86, 256) < AFFORDABLE, "{} on sm_86", ring(sm86, 256));
        assert!(
            ring(sm89, 64) < AFFORDABLE,
            "{} at 64 part rows",
            ring(sm89, 64)
        );
        assert!(ring(sm89, 1) < 70 << 20 && ring(sm86, 1) < 110 << 20);
    }

    /// **The one-budget working set's parts (C6, ABI 51) attribute every byte**: on the 27B at 1 and 1,024 ids, with 0 and 8
    /// lanes, the pass scratch (the verify lanes' one allocation among it), the graphs and the code (the id tables and the
    /// card's runtime overhead) are the figure within the page rounding, and the lanes grow the pass scratch by their
    /// price; the code grows by the id tables alone. **Mutation.** Leave a buffer of the pass or the lanes out of the
    /// scratch: this fails.
    #[test]
    fn the_working_set_parts_attribute_every_byte_under_one_budget() {
        let shape = qwen38();
        let at = |lanes, seats| {
            working_set_in_mode(
                PoolMode::OneBudget,
                &shape,
                (seats, shape.context, 256),
                4,
                lanes,
                Some(24 << 30),
                Some((8, 6)),
                None,
                false,
            )
            .expect("a working set")
        };
        let lanes = at(Some(8), 1).bytes - at(Some(0), 1).bytes;
        for seats in [1, 1_024] {
            for (count, priced) in [(0, 0), (8, lanes)] {
                let answer = at(Some(count), seats);
                let parts = answer.pass_scratch_bytes + answer.graph_bytes + answer.code_bytes;
                assert!(parts <= answer.bytes, "{seats} ids, {count} lanes");
                assert!(
                    answer.bytes - parts < GRANULE,
                    "{seats} ids, {count} lanes: {} unattributed",
                    answer.bytes - parts
                );
                assert_eq!(
                    answer.pass_scratch_bytes - at(Some(0), seats).pass_scratch_bytes,
                    priced,
                    "{seats} ids, {count} lanes: the lanes are the pass scratch's"
                );
                assert!(answer.pass_scratch_bytes > 0 && answer.graph_bytes > 0);
            }
        }
        // the ids' tables are host memory: neither the card's bytes nor a card part grows with them
        assert_eq!(at(Some(0), 1_024).code_bytes, at(Some(0), 1).code_bytes);
        assert!(at(Some(0), 1_024).bytes - at(Some(0), 1).bytes < GRANULE);
        assert!(at(Some(0), 1_024).host_held_bytes > at(Some(0), 1).host_held_bytes);
    }

    /// **The rows the host cuts a drafter for are the rows the seal cuts the engine with** (`engine_pass_rows` against
    /// `engine_limits_rows` over the packed pass, `plan_workspace`'s rule), at every seat count and at a chunk wider than
    /// the packed pass.
    #[test]
    fn the_engines_pass_rows_are_the_seals() {
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("the engine's shape");
        for chunk in [256, 1_024] {
            let packed = packed_prompt_rows(&engine, Some(24 << 30), Some((8, 6)), 1);
            for seats in [1, 128, 1_024] {
                let seal = engine_limits_rows(seats, shape.context, chunk, packed, None)
                    .expect("limits")
                    .max_rows as u64;
                assert_eq!(
                    engine_pass_rows(&shape, chunk, Some(24 << 30), Some((8, 6)), 1),
                    seal,
                    "{chunk}-token chunk, {seats} seats"
                );
            }
        }
    }

    /// **The working set under the one budget has no slope in the seats but the block table an id holds** (the memory plan of
    /// 2026-11-14, the host's contract 3: `bytes + host_held_bytes` at 1,024 ids less the same at one is exactly the named
    /// id-bound table, `(1,024 - 1) x blocks x 4` bytes of `u32` block ids, within one page of the card's rounding, wherever
    /// the backend holds it: the NVIDIA engine's tables are host memory), and the seats' mode, every pool kind on the wire
    /// today, is the figure it always was (the state pages and the verify lanes of the asked seats priced).
    ///
    /// **Mutation.** Price a state page in the one-budget figure, cut its verify lanes by the seats, or leave the table out
    /// of its named term, or move the seats' figure: this fails.
    #[test]
    fn the_one_budget_working_set_has_no_slope_in_the_seats_but_the_id_tables() {
        let shape = qwen38();
        // a seat's row holds one block past its window
        let blocks = shape.context.div_ceil(16) + 1;
        let at = |mode, seats| {
            working_set_in_mode(
                mode,
                &shape,
                (seats, shape.context, 256),
                4,
                None,
                Some(24 << 30),
                Some((8, 9)),
                None,
                false,
            )
            .expect("a working set")
        };
        let held = |mode, seats| {
            let answer = at(mode, seats);
            answer.bytes + answer.host_held_bytes
        };
        let named = (1_024 - 1) * blocks * 4;
        let slope = held(PoolMode::OneBudget, 1_024) - held(PoolMode::OneBudget, 1);
        // the card's part has none: the tables are the host's
        assert!(
            at(PoolMode::OneBudget, 1_024).bytes - at(PoolMode::OneBudget, 1).bytes < GRANULE,
            "the card's bytes grow with the ids"
        );
        assert!(
            slope.abs_diff(named) < GRANULE,
            "slope {slope} against the named id tables {named}"
        );
        // the seats' mode prices the asked seats' records on top of it, and is the figure `working_set_in` answers
        assert!(held(PoolMode::Seats, 1_024) - held(PoolMode::Seats, 1) > named + (1 << 30));
        assert_eq!(
            at(PoolMode::Seats, 8).bytes,
            working_set_in(
                &shape,
                8,
                shape.context,
                256,
                4,
                None,
                Some(24 << 30),
                Some((8, 9)),
                false,
            )
            .expect("a working set")
            .bytes
        );
    }

    /// **A granted host KV store cuts the most blocks its bytes hold**: the store of `n` streamed blocks (every attention
    /// layer's two sides and the spare block) granted to the byte streams `n` blocks past the resident ones and a byte less
    /// streams `n - 1`; the reported store never passes the grant; the ring holds the streamed blocks up to
    /// [`STREAM_RING_SLOTS`]; bytes that hold no block past the spare cut nothing. **Mutation.** Drop the spare block, count
    /// the resident blocks in the store or let the ring pass its bound: this fails.
    #[test]
    fn a_granted_host_store_cuts_the_most_blocks_it_holds() {
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("an engine shape");
        let layers = engine.attention_layers();
        let block = engine.kv_block_bytes_per_layer();
        let store = |blocks| crate::engine::streamed_store_bytes(layers, (block, 0), blocks);
        for (streamed, resident) in [(1_u64, 0_u64), (100, 4_096), (10_000, 2_410)] {
            let exact = kv_host_store_cut(store(streamed), (layers, block), resident, 256, false)
                .expect("a cut");
            assert_eq!(exact.pool_blocks - exact.resident_blocks, streamed);
            assert_eq!(exact.resident_blocks, resident);
            assert_eq!(
                u64::from(exact.ring_slots),
                streamed.min(u64::from(STREAM_RING_SLOTS))
            );
            assert_eq!(host_held_bytes(&engine, Some(exact)), store(streamed));
            let short =
                kv_host_store_cut(store(streamed) - 1, (layers, block), resident, 256, false);
            assert_eq!(
                short.map_or(0, |cut| cut.pool_blocks - cut.resident_blocks),
                streamed - 1
            );
            if let Some(cut) = short {
                assert!(host_held_bytes(&engine, Some(cut)) < store(streamed) - 1);
            }
        }
        assert_eq!(
            kv_host_store_cut(store(0), (layers, block), 0, 256, false),
            None
        );
        assert_eq!(kv_host_store_cut(0, (layers, block), 0, 256, false), None);
    }

    /// **A disk tier's staging sets are priced in the working set's host bytes, beside the store they are cut from**
    /// (decision 8 of ADR-0069's amendment of 2026-11-23): under a plan naming a disk tier the word's cut is the seal's
    /// ([`store_cut_beside_stage_sets`] of the grant, the store over what the sets leave, the ring no wider than a set),
    /// and `host_held_bytes` past the ids' tables and page-locked buffers is that store and [`STAGE_SETS`] sets of its
    /// slots, to the byte, within the grant; with no tier the cut has no set and the whole grant is the store's.
    /// **Mutation.** Leave the sets out of the host figure, or cut the store from the whole grant beside a tier: this fails.
    ///
    /// [`STAGE_SETS`]: tenta_pool_runtime::stage_reads::STAGE_SETS
    #[test]
    fn a_disk_tiers_staging_sets_are_priced_in_the_host_bytes_beside_the_store() {
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("an engine shape");
        let layers = engine.attention_layers();
        let block = engine.kv_block_bytes_per_layer();
        let slot = layers as u64 * block;
        let asked = (1_u64, 8_192_u64, 256_u64);
        let limits =
            working_limits(&engine, asked, None, Some(24 << 30), Some((8, 6))).expect("limits");
        let word = |granted: u64, tier: Option<u64>| {
            let cut = planned_streamed_cut(
                &shape,
                granted,
                asked,
                None,
                (24 << 30, (8, 6)),
                false,
                tier,
            );
            let held = |cut| {
                working_set_in_mode(
                    PoolMode::OneBudget,
                    &shape,
                    asked,
                    4,
                    None,
                    Some(24 << 30),
                    Some((8, 6)),
                    cut,
                    false,
                )
                .expect("a working set")
                .host_held_bytes
            };
            (cut, held(cut) - held(None))
        };
        for granted in [600 * slot + 12_345, 2_000 * slot, 90 * slot] {
            let (store_bytes, slots) = store_cut_beside_stage_sets(
                granted,
                (layers, block),
                1 << 40,
                limits.max_blocks as u64,
            );
            assert!(slots > 0, "{granted}: the grant holds sets beside a store");
            let (cut, host) = word(granted, Some(1 << 40));
            let cut = cut.expect("a cut");
            assert_eq!(cut.stage_slots, slots, "{granted}: the seal's sets");
            assert!(cut.ring_slots <= slots, "{granted}: a ring load fits a set");
            let store = kv_host_store_cut(store_bytes, (layers, block), 0, cut.part_rows, false)
                .expect("a store");
            assert_eq!(
                cut.pool_blocks, store.pool_blocks,
                "{granted}: the store over what the sets leave"
            );
            let sets =
                tenta_pool_runtime::stage_reads::STAGE_SETS as u64 * u64::from(slots) * block;
            assert_eq!(
                host,
                crate::engine::streamed_store_bytes(layers, (block, 0), cut.pool_blocks) + sets,
                "{granted}: the store and the sets"
            );
            assert!(host <= granted, "{granted}: within the grant");
            let (plain, plain_host) = word(granted, None);
            let plain = plain.expect("a cut");
            assert_eq!(plain.stage_slots, 0);
            assert_eq!(
                plain_host,
                crate::engine::streamed_store_bytes(layers, (block, 0), plain.pool_blocks)
            );
            assert!(
                plain.pool_blocks > cut.pool_blocks,
                "{granted}: the sets came out of the store"
            );
        }
    }

    /// **A store that is the disk tier is priced in the working set's host bytes as the engine pins it** (one depth, the
    /// GB10): past the ids' tables and page-locked buffers, `host_held_bytes` is the store's one spare slot and the bounce
    /// sets, [`crate::engine::tier_store::bounce_sets_bytes`] of the cut's set slots over one pool side's block, to the
    /// byte; the sets hold a ring load (the tier's slots, the window's blocks, the ring's most) and one split at least (a
    /// tier of 64 slots under a split of more), and bytes of no slot price nothing. The hybrid 27B and the dense Bielik 7B
    /// alike: both engines open the tier by one body (`engine::tier_store::open_store_as_the_tier_of`).
    /// **Mutation.** Leave the sets or the spare slot out of the host figure, size a set past the window, or below a
    /// split, or refuse the dense shape its cut: this fails.
    #[test]
    fn a_store_that_is_the_tier_is_priced_as_the_engine_pins_it() {
        for shape in [qwen38(), bielik()] {
            a_store_that_is_the_tier_is_priced_for(&shape);
        }
    }

    /// **A working set prices the disk tier's bytes where the seal opens one**
    /// (`crate::plugin::model_tables::priced_tier_bytes`): under the one budget, as the one-depth store for the hybrid and
    /// the dense engine alike, and below a host store for the hybrid alone; nothing outside the one budget or without a
    /// tier.
    ///
    /// **Mutation.** Refuse the dense engine its one-depth bytes (the filter before this commit), or price a dense model's
    /// tier below a host store: a row fails.
    #[test]
    fn the_tier_is_priced_where_the_seal_opens_it() {
        use crate::plugin::model_tables::priced_tier_bytes;
        let tier = Some(1_u64 << 30);
        for (one_budget, dense, below, priced) in [
            (true, false, false, true),
            (true, true, false, true),
            (true, false, true, true),
            (true, true, true, false),
            (false, false, false, false),
            (false, true, false, false),
        ] {
            assert_eq!(
                priced_tier_bytes(tier, one_budget, dense, below).is_some(),
                priced,
                "one budget {one_budget}, dense {dense}, below a host store {below}"
            );
        }
        assert_eq!(priced_tier_bytes(None, true, true, false), None);
    }

    fn a_store_that_is_the_tier_is_priced_for(shape: &ModelShapeRepr) {
        let shape = *shape;
        let engine = engine_shape(&shape).expect("an engine shape");
        let layers = engine.attention_layers();
        let block = engine.kv_block_bytes_per_layer();
        let slot = layers as u64 * block;
        let asked = (1_u64, 8_192_u64, 256_u64);
        let card = (128_u64 << 30, (12, 1));
        let limits =
            working_limits(&engine, asked, None, Some(card.0), Some(card.1)).expect("limits");
        let held = |cut| {
            working_set_in_mode(
                PoolMode::OneBudget,
                &shape,
                asked,
                4,
                None,
                Some(card.0),
                Some(card.1),
                cut,
                true,
            )
            .expect("a working set")
            .host_held_bytes
        };
        for tier in [64 * slot + 17, 1 << 40] {
            let cut = planned_one_depth_cut(&shape, tier, asked, None, card, false).expect("a cut");
            let split = crate::engine::tier_store::largest_split_blocks(
                crate::kernel::Target::Sm121a,
                engine.kv_heads,
                limits.max_blocks * 16,
            );
            let sets = u32::try_from(tier / slot)
                .unwrap_or(u32::MAX)
                .min(u32::try_from(limits.max_blocks).expect("blocks"))
                .min(STREAM_RING_SLOTS)
                .max(u32::try_from(split).expect("a split"));
            assert_eq!((cut.stage_slots, cut.ring_slots), (sets, sets), "{tier}");
            assert_eq!(
                (cut.pool_blocks, cut.resident_blocks),
                (0, 0),
                "no host store"
            );
            assert_eq!(
                held(Some(cut)) - held(None),
                crate::engine::streamed_store_bytes(layers, (block, 0), 0)
                    + crate::engine::tier_store::bounce_sets_bytes(sets, block / 2)
                    + crate::engine::tier_store::spill_sets_bytes(split, block / 2),
                "{tier}: the spare slot, the bounce sets and the spill sets the engine pins"
            );
            // the spill sets: two sets, keys and values, one layer's split a side
            assert_eq!(cut.spill_set_blocks as usize, split, "{tier}");
            assert_eq!(
                crate::engine::tier_store::spill_sets_bytes(split, block / 2),
                2 * split as u64 * block,
                "{tier}"
            );
        }
        assert_eq!(
            planned_one_depth_cut(&shape, slot - 1, asked, None, card, false),
            None
        );
    }

    /// **The host bytes a working set reports are the streamed store the engine registers, to the byte**: a streamed cut
    /// of the 27B's pool reports `host_store_bytes` of its blocks past the resident prefix (two sides, every attention
    /// layer, one spare block) in `host_held_bytes`, the working-set word (no cut) reports zero, and the rest of the
    /// working set does not move. **Mutation.** Count the resident blocks, drop the spare block, a side or a layer, or
    /// report the cut on the word: this fails. The card's part grows by the cut's rings, tables and records and by the
    /// page tables of the store it registers.
    #[test]
    fn a_streamed_cut_reports_its_host_store_and_the_word_reports_none() {
        let shape = qwen38();
        let engine = engine_shape(&shape).expect("an engine shape");
        let at = |streamed| {
            working_set_in_mode(
                PoolMode::Seats,
                &shape,
                (8, 32_768, 256),
                4,
                None,
                Some(24 << 30),
                Some((8, 6)),
                streamed,
                false,
            )
            .expect("a working set")
        };
        let cut = StreamedCut {
            pool_blocks: 20_000,
            resident_blocks: 4_096,
            ring_slots: 512,
            part_rows: 256,
            kv_e4m3: false,
            stage_slots: 0,
            spill_set_blocks: 0,
            lane_bytes: 0,
        };
        let streamed = at(Some(cut));
        // the ids' block tables are host memory beside the store, the same in either cut
        let tables = at(None).host_held_bytes;
        // 16 attention layers, keys and values of 4 key heads of 256 in f16: 32 KiB a block a side
        assert_eq!(engine.attention_layers(), 16);
        let side = 4 * 16 * 256 * 2;
        assert_eq!(
            streamed.host_held_bytes - tables,
            2 * 16 * (20_000 - 4_096 + 1) * side
        );
        assert_eq!(
            streamed.host_held_bytes - tables,
            crate::engine::streamed_store_bytes(
                16,
                (engine.kv_block_bytes_per_layer(), 0),
                20_000 - 4_096
            )
        );
        // an E4M3 pool's block a side is 256 codes a position and key head (the layer's scales are the launch's)
        let e4m3 = at(Some(StreamedCut {
            kv_e4m3: true,
            ..cut
        }));
        assert_eq!(
            e4m3.host_held_bytes - tables,
            2 * 16 * (20_000 - 4_096 + 1) * (4 * 16 * 256)
        );
        let plain = at(None);
        assert_eq!(plain.host_held_bytes, tables);
        // the card's working set grows by the rings, the tables and the records of 256 rows of a seat past the ring
        let limits = working_limits(
            &engine,
            (8, 32_768, 256),
            None,
            Some(24 << 30),
            Some((8, 6)),
        )
        .expect("limits");
        let card = crate::engine::streamed_device_bytes(
            &engine,
            &limits,
            (crate::kernel::Target::Sm86, false),
            (512, 256),
        );
        let records = 256
            * 24
            * crate::engine::flash_decode_figures(crate::kernel::Target::Sm86, 256, 24, 4, &limits)
                .expect("a plan")
                .1 as u64
            * 260
            * 4;
        let rings = 2 * 2 * 513 * side;
        let tables = 2 * 4 * (limits.max_blocks * limits.max_rows) as u64;
        assert_eq!(card, rings + tables + records);
        // and by the card's page tables of the store it registers beside the page-locked buffers, its pieces the bytes it
        // reports
        assert_eq!(
            host_held_pieces(&engine, Some(cut), false)
                .iter()
                .sum::<u64>(),
            host_held_bytes(&engine, Some(cut))
        );
        let pages = |cut| {
            super::super::runtime_overhead::registration_table_bytes(
                Some((8, 6)),
                host_held_pieces(&engine, cut, false)
                    .into_iter()
                    .chain(engine.host_pinned_pieces(&limits, 1)),
                0,
            )
        };
        let card = card + pages(Some(cut)) - pages(None);
        assert!(
            streamed.bytes + GRANULE > plain.bytes + card
                && streamed.bytes < plain.bytes + card + 2 * GRANULE,
            "{} against {} + {card}",
            streamed.bytes,
            plain.bytes
        );
        assert_eq!(
            working_set_in(
                &shape,
                8,
                32_768,
                256,
                4,
                None,
                Some(24 << 30),
                Some((8, 6)),
                false,
            )
            .expect("a working set")
            .host_held_bytes,
            plain.host_held_bytes,
            "the word names no streamed cut: its ids' tables alone"
        );
    }

    /// **NVIDIA's lists priced by the shared model** (ADR-0069 step 7): the answer of three representative working sets
    /// to the byte, every part adding up to the budget, against what NVIDIA's own arithmetic answered before it (one
    /// figure rounded once to the page, a fixed allocation count of 30 and two a recurrent layer, the seats' state
    /// pages and every engine but the hybrid one unattributed). **The 27B under one budget on the 3090** (1 x 2,048, a
    /// pass of 256): 31 allocations (126 before), 5,832,720,384 B (5,826,424,832 before: the image rows' and the graphs'
    /// allocations each in whole pages, 3,072 and 1,432 B, one page past the one rounding of their sum, and the 6,291,456 B
    /// a prompt pass that stops at a layer's end keeps its rows in, `prompt_cut::kept_bytes`), pass scratch 5,738,340,352
    /// and graphs 94,380,032 (by the same pages). **The 27B in a pool of seats on the 4090** (8 x 4,096,
    /// 8 lanes): 128 allocations (126), 3,750,076,416 B (3,750,072,320), the eight seats' state and window pages now
    /// the pass scratch's (3,193,446,400, 1,922,569,216 before) and the runtime overhead the code's. **Whisper base on
    /// the 3090** (8 x 4,096, 8 lanes): the dense engine's buffers and the encoder's, two allocations, 643,907,584 B
    /// (643,903,488), every byte the pass scratch's (none attributed before). Host figures: each of the two row
    /// staging regions in whole host pages, the parameters of 128 drawn picks (ABI 70) in it. A vision tower has a
    /// list of its own (`a_vision_tower_is_priced_by_its_own_block`).
    /// **Mutation.** Price an allocation past the page, drop the image rows, the seats' pages, a part or the runtime
    /// overhead from its list: a figure here moves.
    #[test]
    fn nvidias_lists_are_priced_by_the_shared_model() {
        let at = |mode, shape: &ModelShapeRepr, ask, lanes, capability| {
            working_set_in_mode(
                mode,
                shape,
                ask,
                4,
                lanes,
                Some(24 << 30),
                Some(capability),
                None,
                false,
            )
            .expect("a working set")
        };
        // (allocations, bytes, pass scratch, graphs, code, host held)
        let cases = [
            (
                at(
                    PoolMode::OneBudget,
                    &qwen38(),
                    (1, 2_048, 256),
                    None,
                    (8, 6),
                ),
                (31, 5_832_720_384, 5_738_340_352, 94_380_032, 0, 261_652_996),
            ),
            (
                at(PoolMode::Seats, &qwen38(), (8, 4_096, 256), Some(8), (8, 9)),
                (
                    128,
                    3_750_076_416,
                    3_193_446_400,
                    137_199_616,
                    419_430_400,
                    261_922_848,
                ),
            ),
            (
                at(
                    PoolMode::Seats,
                    &whisper_base(),
                    (8, 4_096, 256),
                    Some(8),
                    (8, 6),
                ),
                // the dense decoder's step buffers as its build allocates them (the logits of the logit rows alone), each
                // its own allocation, beside the speech engine's windows (`speech_extra_bytes`)
                (14, 462_233_600, 462_233_600, 0, 0, 0),
            ),
        ];
        for (working, (allocations, bytes, pass_scratch, graphs, code, host_held)) in cases {
            assert_eq!(
                (
                    working.allocations,
                    working.bytes,
                    working.pass_scratch_bytes,
                    working.graph_bytes,
                    working.code_bytes,
                    working.host_held_bytes,
                ),
                (allocations, bytes, pass_scratch, graphs, code, host_held)
            );
            assert_eq!(working.budgeted, working.bytes);
            assert_eq!(working.attributed_bytes(), working.budgeted);
            assert_eq!(
                (
                    working.exchange_bytes,
                    working.weights_prepared_bytes,
                    working.host_resident_weight_bytes,
                    working.device_weight_bytes,
                ),
                (0, 0, 0, 0)
            );
        }
    }

    /// **The move pool is priced in the host's chunks**, each one registration beside the engine's: the backend's chunk
    /// is the host's, and a plan naming 4 GiB of move pool prices its 16 chunks of 256 MiB (four pages on sm_86, none
    /// where the architecture is not measured or the plan names none); a part chunk past the whole ones is never
    /// registered (`tier_moves` reserves whole chunks), so it is priced as nothing.
    ///
    /// **Mutation.** Price the move pool as one piece of 4 GiB, or leave it out: the pages below move; price the part
    /// chunk: the 4 GiB plus 255 MiB plan beside 2,816 MiB of the engine's takes a seventh page.
    #[test]
    fn the_move_pool_is_priced_in_the_hosts_chunks() {
        use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
        assert_eq!(
            MOVE_POOL_CHUNK_BYTES,
            tenta_serving::tier_moves::MOVE_CHUNK_BYTES
        );
        let plan = [Role::request(
            tenta_device::plugin::repr::precision_role::MOVE_POOL,
            Role::REQUIRED,
            Role::NATIVE,
            [4 << 30, 0, 0, 0],
        )];
        let pages = |registered: Vec<u64>, plan: Option<&[Role]>, at| {
            registration_tables(registered, plan, at).unwrap_or(0) / (2 << 20)
        };
        let part = [Role::request(
            tenta_device::plugin::repr::precision_role::MOVE_POOL,
            Role::REQUIRED,
            Role::NATIVE,
            [(4 << 30) + (255 << 20), 0, 0, 0],
        )];
        // 2,816.5 MiB + 16 x 256.5 MiB + 224 MiB is 7,144.5 MiB: six whole GiB; the part chunk's 255.5 MiB would make
        // it 7,400 MiB, seven
        assert_eq!(pages(vec![2816 << 20], Some(&part), Some((8, 6))), 6);
        assert_eq!(pages(vec![2816 << 20], Some(&plan), Some((8, 6))), 6);
        // 16 x (256 MiB + 512 KiB) + 224 MiB is 4,328 MiB: four whole GiB
        assert_eq!(pages(Vec::new(), Some(&plan), Some((8, 6))), 4);
        // beside E2B's 1.2 GB logits block: five, as the card took them
        assert_eq!(pages(vec![1_224_720_384], Some(&plan), Some((8, 6))), 5);
        assert_eq!(pages(vec![1_224_720_384], None, Some((8, 6))), 1);
        assert_eq!(pages(Vec::new(), Some(&plan), Some((8, 9))), 0);
        assert_eq!(pages(Vec::new(), None, Some((8, 6))), 0);
    }

    /// **The workspaces of a process share one rule a card** (role 22, `host-registrations`): two models on one card,
    /// the first priced beside nothing and the second beside the first's bytes as the workspace before it, are priced
    /// together the pages the rule takes over both with one lead, never two leads; a replica's card, priced beside its
    /// sibling's bytes on the other card, pays for them as the card measured (`cross.txt`); a plan naming no other
    /// workspace prices its own pieces as before.
    ///
    /// **Mutation.** Price the second workspace's own pieces beside the first's without taking off what the first
    /// priced, or leave the bytes beside out: the card's sum here moves.
    #[test]
    fn the_workspaces_of_a_process_share_one_rule_a_card() {
        use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
        const MIB: u64 = 1 << 20;
        let beside = |bytes: u64, before: u64| {
            [Role::request(
                tenta_device::plugin::repr::precision_role::HOST_REGISTRATIONS,
                Role::PREFERRED,
                Role::NATIVE,
                [bytes, before, 0, 0],
            )]
        };
        let pages = |registered: Vec<u64>, plan: Option<&[Role]>| {
            registration_tables(registered, plan, Some((8, 6))).unwrap_or(0) / (2 * MIB)
        };
        // Bielik's 74 store chunks of 255 MiB, its last chunk, spare slot and buffers (19 pages alone) beside a small
        // model's 3 chunks, spare slot and 120 MiB of buffers (one page alone): 19 pages over both maps with one lead, 20
        // with a lead each
        let small: Vec<u64> = std::iter::repeat_n(267_386_880, 3)
            .chain([2_088_960, 120 * MIB])
            .collect();
        let large: Vec<u64> = std::iter::repeat_n(267_386_880, 74)
            .chain([34_078_720, 2_088_960, 270_051_840])
            .collect();
        let small_bytes: u64 = small.iter().sum();
        assert_eq!(pages(small.clone(), None), 1);
        assert_eq!(pages(large.clone(), None), 19);
        let both: Vec<u64> = small.iter().chain(&large).copied().collect();
        let together = pages(both, None);
        assert_eq!(together, 19);
        let shared = pages(small.clone(), None)
            + pages(large.clone(), Some(&beside(small_bytes, small_bytes)));
        assert_eq!(
            shared, together,
            "the card's pages shared between its two workspaces"
        );
        assert_eq!(pages(small.clone(), None) + pages(large.clone(), None), 20);
        // a replica's card pays for its sibling's registrations on the other card as its own
        let sibling: u64 = large.iter().sum();
        let replica = pages(large.clone(), Some(&beside(sibling, 0)));
        let doubled: Vec<u64> = large.iter().chain(&large).copied().collect();
        assert_eq!(replica, 37);
        assert_eq!(pages(doubled, None), 37);
    }

    /// **Muse Glimmer's dense program packs a chunk of each of eight seats a call on one card** (TF-P02-141): 2,048 rows
    /// on every architecture of a known card, its start-line rule naming them; none over a tensor group or on an unknown
    /// card; Gemma 4's dense program keeps one chunk a call.
    ///
    /// **Mutation caught:** the Muse arm dropped (the call falls to the dense engine's zero), its rule left to the
    /// architecture's table (the GB10 has no entry), Gemma 4 recognised as Muse, a group packed.
    #[test]
    fn muse_glimmer_packs_eight_chunks_a_call_on_one_card() {
        let muse = crate::plugin::model_load::shape_repr(
            &tenta_execution_artifact::muse_glimmer_30b_block()
                .model_shape()
                .expect("the 30B's shape"),
        );
        let card = Some(128_u64 << 30);
        assert!(packs_rewinding_prompts(&muse));
        for capability in [Some((12, 1)), Some((8, 6)), Some((8, 9))] {
            assert_eq!(prefill_call_rows(&muse, card, capability, 1), 2048);
            assert_eq!(
                prefill_call_rule(&muse, card, capability, 1),
                "pass_rule=muse-glimmer-packed-call prefill_call_rows=2048 call_seats=8"
            );
        }
        assert_eq!(prefill_call_rows(&muse, card, Some((12, 1)), 2), 0);
        assert_eq!(prefill_call_rows(&muse, None, Some((12, 1)), 1), 0);
        let (gemma4, _) = gemma4_e2b();
        assert!(!packs_rewinding_prompts(&gemma4));
        assert_eq!(prefill_call_rows(&gemma4, card, Some((12, 1)), 1), 0);
        assert_eq!(prefill_call_rows(&gemma4, card, Some((8, 6)), 1), 0);
    }

    /// The closed Gemma 4 E2B shape as the wire carries it, and its block.
    fn gemma4_e2b() -> (ModelShapeRepr, tenta_execution_artifact::Gemma4Metadata) {
        let (honest, block) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(0);
        (crate::plugin::model_load::shape_repr(&honest), block)
    }

    /// **A Gemma 4 pool block is its rows'** (`KvRows`), never the wire shape's widest figures: E2B's 9 rows of 512
    /// half-precision elements over a block's 16 positions are 16,384 bytes a row a side, 294,912 a block over every row
    /// and both sides; the engine shape the seal plans its pool by (`plan_workspace`) is one lane's (`KvRows::lanes`: 3
    /// rows), its block a third of that, 98,304 bytes, the lanes sharing the pool's blocks; an E4M3 pair is refused by
    /// name.
    ///
    /// **Mutation.** Price the wire shape (35 layers of 512): the rows and the block fail; price the engine's block over
    /// every row: the lane's checks fail; drop the E4M3 refusal: the pair is priced at a byte an element; let a layout of
    /// no size through to the dense figures: the last checks fail.
    #[test]
    fn a_gemma4_pool_block_is_its_rows() {
        let (shape, _) = gemma4_e2b();
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let block = kv_block_bytes(&shape, fp16, fp16, true).expect("a half-precision block");
        assert_eq!(
            (
                block.cache_layers,
                block.key_bytes_per_block,
                block.value_bytes_per_block,
                block.block_positions
            ),
            (9, 16_384, 16_384, 16)
        );
        let engine = engine_shape(&shape).expect("the rows' shape");
        assert_eq!(
            (engine.layers, engine.kv_heads, engine.head_dim),
            (3, 1, 512)
        );
        assert_eq!(engine.interval, 1, "every row caches");
        assert_eq!(
            engine.kv_block_bytes_per_layer() * engine.attention_layers() as u64,
            98_304
        );
        // an E4M3 pool's block is its codes', half the bytes
        let e4m3 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
        let codes = kv_block_bytes(&shape, e4m3, e4m3, true).expect("a pool of codes");
        assert_eq!(
            (
                codes.cache_layers,
                codes.key_bytes_per_block,
                codes.value_bytes_per_block
            ),
            (9, 8_192, 8_192)
        );
        // a card that builds no code pool prices the asked E4M3 cache as the half-precision pool its seal cuts
        let fallen = kv_block_bytes(&shape, e4m3, e4m3, false).expect("a fallen-back pool");
        assert_eq!(
            (
                fallen.key_encoding,
                fallen.key_bytes_per_block,
                fallen.value_bytes_per_block
            ),
            (e4m3, 16_384, 16_384)
        );
        assert_eq!(
            fallen.most_pool_bytes,
            kv_block_bytes(&shape, fp16, fp16, true)
                .expect("a half block")
                .most_pool_bytes
        );
        // a layout beside figures of no Gemma 4 size is refused by the shared sentence, never priced by its widest
        // figures (E2B's 35 layers of 512)
        let mut no_size_shape = shape;
        no_size_shape.hidden += 256;
        let no_size = tenta_pool_runtime::LAYOUT_OF_NO_SIZE;
        assert!(matches!(
            kv_block_bytes(&no_size_shape, fp16, fp16, true),
            Err(NvidiaRefusal::PlacementUnanswered(why)) if why == no_size
        ));
        assert!(matches!(
            engine_shape(&no_size_shape),
            Err(NvidiaRefusal::PlacementUnanswered(why)) if why == no_size
        ));
    }

    /// **Gemma 4's pass scratch prices every buffer its build allocates, and its host part the angle tables**: the two
    /// tables of `max_blocks * 16` positions (E2B's sliding head of 256 and full head of 512, `f32`) grow with the reach a
    /// seat's blocks give and are mapped host memory the card reads in place, priced in the host part and the card's page
    /// tables, never in the pass scratch; the engine's own buffers (`DenseBuffers::sizes`: the logits of a 262,144-word
    /// vocabulary a logit row first) are among the sizes, and the working parts' pass scratch is their allocations on the
    /// card, the figure `plan_workspace` charges ([`layered_working_bytes`]), with the card's runtime overhead as code and
    /// nothing priced for graphs; the host part is the row staging of E2B's three lanes, the tables of the two past the
    /// first and the angle tables.
    ///
    /// **Mutation.** Leave the angle tables out of the host part, or keep them in the sizes: the table checks fail; price
    /// the Llama program's buffers for the rows' shape: the scratch differs from the sizes' allocations; price one lane's
    /// host part: the host check fails.
    #[test]
    fn the_gemma4_working_set_prices_its_angle_tables_and_buffers() {
        let (shape, block) = gemma4_e2b();
        let (honest, _) = tenta_pool_runtime::layered_of(&shape)
            .and_then(tenta_pool_runtime::gemma4_or_refused)
            .expect("a layout of its size")
            .expect("a Gemma 4 shape");
        let query = |seats: u64, positions: u64| NvidiaCardQuery {
            mode: PoolMode::Seats,
            seats,
            positions,
            chunk_tokens: 256,
            state_value_bytes: 2,
            verify_lanes: None,
            card_total: Some(24 << 30),
            compute_capability: Some((8, 6)),
            streamed: None,
            integrated: false,
            beside: None,
        };
        let engine = engine_shape(&shape).expect("the rows' shape");
        for (seats, positions) in [(4, 8_192), (16, 32_768), (1, 131_072)] {
            let query = query(seats, positions);
            let limits = working_limits(
                &engine,
                (seats, positions, 256),
                None,
                query.card_total,
                query.compute_capability,
            )
            .expect("limits");
            let reach = limits.max_blocks as u64 * 16;
            assert!(reach >= positions, "{reach} reaches {positions}");
            let sizes = crate::dense::gemma4_step_buffer_sizes(
                &honest,
                &block,
                &limits,
                Some(crate::kernel::Target::Sm86),
                (limits.max_rows, 1, &[]),
            )
            .expect("sizes");
            let angles = [reach * 256 * 4, reach * 512 * 4];
            assert_eq!(
                crate::dense::gemma4_angle_table_pieces(&block, &limits),
                Some(angles),
                "the angle tables"
            );
            assert!(
                !sizes.ends_with(&angles),
                "the angle tables are no step buffer"
            );
            assert!(
                sizes.contains(&(262_144 * 4 * limits.logit_rows() as u64)),
                "the logits of the logit rows"
            );
            let parts = card_working_parts(&shape, &query).expect("parts");
            assert_eq!(
                parts.pass_scratch,
                crate::engine::held_allocations(sizes, false)
            );
            assert_eq!(
                parts.pass_scratch.iter().sum::<u64>(),
                layered_working_bytes(&shape, &limits, Some(crate::kernel::Target::Sm86), false)
                    .expect("a Gemma 4 shape")
                    .expect("its buffers")
            );
            assert!(parts.graphs.is_empty() && parts.device_weights == 0);
            assert_eq!(
                parts.host_held,
                engine.host_pinned_bytes(&limits, 3)
                    + gemma4_lane_table_bytes(&limits, 3).expect("priced")
                    + angles.iter().sum::<u64>(),
                "E2B's three lanes' row staging, their further lanes' tables and the angle tables"
            );
            assert_eq!(
                parts.code.iter().sum::<u64>(),
                super::super::runtime_overhead::runtime_overhead_bytes(Some((8, 6)))
            );
        }
    }

    /// **A spread `qwen4-exp` model takes no host store, one card does, and no road takes the disk tier**
    /// ([`stream_plan_refusal`]): a plan naming a host store (role 19) is refused by [`STREAM_SPREAD_NO_HOST_STORE`] for a
    /// tensor group or a span by layers and run on one card; a plan naming the disk tier (role 21) is refused by
    /// [`STREAM_NO_DISK_TIER`] either way; a plan of neither is run.
    ///
    /// **Mutation.** Drop the spread test: the group's row answers no sentence and fails.
    #[test]
    fn a_spread_stream_refuses_a_host_store_by_name() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let store = [Role::request(
            role::KV_HOST_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [1 << 30, 0, 0, 0],
        )];
        let disk = [Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [1 << 30, 0, 0, 0],
        )];
        assert_eq!(
            stream_plan_refusal(&store, true),
            Some(STREAM_SPREAD_NO_HOST_STORE)
        );
        assert_eq!(stream_plan_refusal(&store, false), None);
        assert_eq!(stream_plan_refusal(&disk, true), Some(STREAM_NO_DISK_TIER));
        assert_eq!(stream_plan_refusal(&disk, false), Some(STREAM_NO_DISK_TIER));
        assert_eq!(stream_plan_refusal(&[], true), None);
    }

    /// **Every road Gemma 4's program does not take on this backend is refused by its sentence before anything moves**:
    /// a tensor group's placement without its manifest ([`GEMMA4_GROUP_BY_MANIFEST`]), a plan naming the key/value disk
    /// store (role 21) ([`GEMMA4_NO_DISK_TIER`]) or the E4M3 cache ([`GEMMA4_HALF_POOL`]); a plan of the pool's accounting
    /// alone, or with a host store (role 19), is run. The working set itself refuses a card of no projection build
    /// ([`GEMMA4_NO_PROJECTION_BUILD`]: a card of no kernels) and a plan beside it naming the disk tier, the sentences the
    /// load's admission and the plan word answer.
    ///
    /// **Mutation.** Drop any one test: its row answers another sentence (or none) and fails.
    /// **What VoxCPM2 refuses of a plan, and its cache's fallback**: the exact road, a pool outside the one byte budget
    /// and a required E4M3 cache are refused by name; a preferred E4M3 cache is answered native, never honoured.
    #[test]
    fn voxcpm2_refuses_the_exact_road_and_an_e4m3_cache() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let entry = |which: u32, requirement: u32, encoding: u32, first: u64| {
            Role::request(which, requirement, encoding, [first, 0, 0, 0])
        };
        let accounting = entry(role::POOL_ACCOUNTING, Role::REQUIRED, Role::NATIVE, 1);
        assert_eq!(voxcpm2_plan_refusal(&[accounting]), None);
        assert!(voxcpm2_plan_refusal(&[]).is_some_and(|why| why.contains("one byte budget")));
        let exact = entry(role::PROMPT_ACTIVATION, Role::REQUIRED, Role::NATIVE, 0);
        assert!(
            voxcpm2_plan_refusal(&[accounting, exact])
                .is_some_and(|why| why.contains("CPU oracle"))
        );
        let e4m3 = crate::plugin::precision::PLAN_E4M3;
        let required = [
            accounting,
            entry(role::KV_CACHE_KEY, Role::REQUIRED, e4m3, 0),
            entry(role::KV_CACHE_VALUE, Role::REQUIRED, e4m3, 0),
        ];
        assert!(voxcpm2_plan_refusal(&required).is_some_and(|why| why.contains("E4M3")));
        let preferred = [
            accounting,
            entry(role::KV_CACHE_KEY, Role::PREFERRED, e4m3, 0),
            entry(role::KV_CACHE_VALUE, Role::PREFERRED, e4m3, 0),
        ];
        assert_eq!(voxcpm2_plan_refusal(&preferred), None);
        let mut answers: Vec<Role> = preferred
            .iter()
            .map(|entry| Role::answer(entry, entry.encoding, [0; 4], Role::REASON_HONOURED))
            .collect();
        voxcpm2_cache_falls_back(&preferred, &mut answers);
        assert!(
            answers[1..]
                .iter()
                .all(|answer| answer.encoding == Role::NATIVE && !answer.honoured())
        );
        assert!(answers[0].honoured());
    }

    #[test]
    fn every_road_gemma4_does_not_take_is_refused_by_name() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let (shape, _) = gemma4_e2b();
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let group = tenta_device::plugin::repr::TensorPlacementQueryRepr::new(
            2,
            (fp16, fp16),
            4,
            8_192,
            256,
        );
        assert_eq!(
            crate::plugin::span::tensor_placement_with(&shape, &group, None, Some((8, 6)), None),
            Err(GEMMA4_GROUP_BY_MANIFEST.to_owned())
        );
        let entry = |which: u32, encoding: u32, first: u64| {
            Role::request(which, Role::REQUIRED, encoding, [first, 0, 0, 0])
        };
        let accounting = entry(role::POOL_ACCOUNTING, Role::NATIVE, 1);
        assert_eq!(gemma4_plan_refusal(&[accounting], false), None);
        assert_eq!(
            gemma4_plan_refusal(
                &[
                    accounting,
                    entry(role::KV_HOST_STORE, Role::NATIVE, 1 << 30)
                ],
                false
            ),
            None
        );
        assert_eq!(
            gemma4_plan_refusal(
                &[
                    accounting,
                    entry(role::KV_DISK_STORE, Role::NATIVE, 1 << 30)
                ],
                true
            ),
            Some(GEMMA4_NO_DISK_TIER)
        );
        let e4m3 = crate::plugin::precision::PLAN_E4M3;
        let cache = [
            entry(role::KV_CACHE_KEY, e4m3, 0),
            entry(role::KV_CACHE_VALUE, e4m3, 0),
        ];
        assert_eq!(gemma4_plan_refusal(&cache, false), Some(GEMMA4_HALF_POOL));
        assert_eq!(gemma4_plan_refusal(&cache, true), None);
        // a preferred cache (a release's declaration) is no refusal: off the card that builds it, it falls back
        let preferred = [
            Role::request(role::KV_CACHE_KEY, Role::PREFERRED, e4m3, [0; 4]),
            Role::request(role::KV_CACHE_VALUE, Role::PREFERRED, e4m3, [0; 4]),
        ];
        assert_eq!(gemma4_plan_refusal(&preferred, false), None);
        let honoured = |codes_built: bool| {
            let mut answers: Vec<Role> = preferred
                .iter()
                .map(|entry| Role::answer(entry, e4m3, [0; 4], Role::REASON_HONOURED))
                .collect();
            gemma4_cache_falls_back(&preferred, &mut answers, codes_built);
            answers.iter().all(|answer| answer.encoding == e4m3)
        };
        assert!(honoured(true));
        assert!(!honoured(false));
        assert!(gemma4_codes_built(Some((12, 1))));
        assert!(gemma4_codes_built(Some((8, 6))) && gemma4_codes_built(Some((8, 9))));
        assert!(!gemma4_codes_built(Some((7, 5))));
        assert!(!gemma4_codes_built(None));
        assert_eq!(gemma4_card_refusal((8, 6)), None);
        assert_eq!(gemma4_card_refusal((8, 9)), None);
        assert_eq!(gemma4_card_refusal((12, 1)), None);
        assert_eq!(
            gemma4_card_refusal((7, 5)),
            Some(GEMMA4_NO_PROJECTION_BUILD)
        );
        let hash = |schema: &str| {
            tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new(schema, 1).expect("a schema"),
                [1; 32],
            )
        };
        let profile = tenta_execution_artifact::resident_profiles()
            .expect("the profiles")
            .iter()
            .find(|profile| profile.name == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE)
            .expect("the Gemma 4 text profile")
            .descriptor();
        let parts = |capability, plan: Vec<Role>| {
            let beside = PricedBeside {
                manifest: tenta_execution_artifact::ExecutionManifest {
                    profile: profile.clone(),
                    model_snapshot_hash: hash("model-snapshot"),
                    binding_schema_id: "decode-v1".to_owned(),
                    binding_schema_version: 1,
                    binding_schema_hash: hash("tentaforge-binding-schema"),
                    schedule_class: 1,
                    schedule_hash: hash("tentaforge-execution-schedule"),
                    spans: Vec::new(),
                    tensors: Vec::new(),
                    sections: Vec::new(),
                    regions: Vec::new(),
                },
                metadata: None,
                plan,
            };
            card_working_parts(
                &shape,
                &NvidiaCardQuery {
                    mode: PoolMode::Seats,
                    seats: 4,
                    positions: 8_192,
                    chunk_tokens: 256,
                    state_value_bytes: 2,
                    verify_lanes: None,
                    card_total: Some(24 << 30),
                    compute_capability: Some(capability),
                    streamed: None,
                    integrated: false,
                    beside: Some(beside),
                },
            )
        };
        assert!(parts((8, 6), vec![accounting]).is_ok());
        assert!(parts((8, 9), vec![accounting]).is_ok());
        assert!(parts((12, 1), vec![accounting]).is_ok());
        assert!(
            parts(
                (8, 6),
                vec![
                    accounting,
                    entry(role::KV_HOST_STORE, Role::NATIVE, 1 << 30)
                ]
            )
            .is_ok()
        );
        for (capability, plan, why) in [
            ((7, 5), vec![accounting], GEMMA4_NO_PROJECTION_BUILD),
            (
                (8, 6),
                vec![
                    accounting,
                    entry(role::KV_DISK_STORE, Role::NATIVE, 1 << 30),
                ],
                GEMMA4_NO_DISK_TIER,
            ),
        ] {
            assert!(
                matches!(
                    parts(capability, plan),
                    Err(NvidiaRefusal::PlacementUnanswered(sentence)) if sentence == why
                ),
                "{capability:?}: {why}"
            );
        }
    }

    /// **Nano's tower refuses the exact prompt by name, and no other word of a start.** The default prompt of the text
    /// model it stands beside is a preference, and the decode is no part of a tower.
    ///
    /// **Mutation.** Read a preferred entry as required, or the decode's entry as the prompt's: this fails.
    #[test]
    fn a_nano_tower_names_the_exact_prompt_it_does_not_run() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let asked = |role, requirement, encoding| {
            nano_tower_plan_refusal(&[Role::request(role, requirement, encoding, [0; 4])])
        };
        for encoding in [Role::NATIVE, crate::plugin::precision::PLAN_F32] {
            assert_eq!(
                asked(role::PROMPT_ACTIVATION, Role::REQUIRED, encoding),
                Some(NANO_TOWER_EXACT_REFUSED)
            );
            assert_eq!(
                asked(role::PROMPT_ACTIVATION, Role::PREFERRED, encoding),
                None
            );
            assert_eq!(
                asked(role::DECODE_ACTIVATION, Role::REQUIRED, encoding),
                None
            );
        }
        let blocks = crate::plugin::precision::PLAN_Q8_BLOCKS;
        assert_eq!(asked(role::PROMPT_ACTIVATION, Role::REQUIRED, blocks), None);
        assert!(NANO_TOWER_EXACT_REFUSED.contains("--prompt-precision exact"));
    }
}
