// =============================================================================
// File: span.rs
// Description: ABI 21 group 23 and ABI 23 group 25 on the NVIDIA engine: a load run as a tensor group of 2 or 4
//              cards of this process (`span_tensor`), what each rank of such a group holds before anything is
//              loaded (`get_tensor_placement`), the links its seal measured (`get_tensor_links`) and each rank's
//              ledger (`get_stage_ledger`); the engine a sealed model steps, one card's or the group's.
// Example: let engine = span::seal_engine(&card, Some(&cards), &sealed, limits)?;
// =============================================================================

//! **What a rank holds is one rule.** The hybrid model's group is `crate::tp::TensorGroup<Engine>`: rank `r` of `N` holds
//! the shares the shared residency rule cuts (`tenta_tensor_parallel::residency::OwnHeadsShape`, the one the host's span
//! ledger and the planner read): its feed-forward rows, its value heads and the key heads they read, its key/value head
//! of the attention layers and the query heads that read it, its rows of the vocabulary head, and every replicated
//! tensor. A dense model's group is `crate::tp::TensorGroup<DenseEngine>`, each rank its pieces of the rule's runs over
//! the manifest (`ShardModel`, read at `span_tensor`). [`tensor_placement`] and [`dense_tensor_placement`] answer each
//! rank's weights by that rule before any load; the seal counts the bytes each rank actually read of the sealed arena
//! and refuses by name a rank whose count is another figure, so the ledger `get_stage_ledger` answers is the placement
//! the host cut the pool beside.
//!
//! **What is refused, by name** (`span_tensor`, before any card is touched): fewer than two or more than four ranks
//! (the model's four key/value heads, one a rank), three ranks (a rank holds whole pieces of the canonical eight),
//! rank zero on another card than the load's, a card named twice, ranks under another envelope or of another compute
//! capability, and a span after the first chunk. A rank on a card
//! another process holds is refused when the host opens it (`open_device` answers `BUSY`: the driver layer's card
//! lock). A group across processes (group 27) is not offered. A layer span (`span_model`) is refused: this engine
//! splits a model by heads, never by layers.

use std::sync::Arc;

use crate::dense::DenseEngine;
use crate::driver::{Card, DeviceBuffer};
use crate::engine::{
    Engine, EngineError, EngineLimits, EngineShape, PassImages, SpeculativeRun, StepRow,
};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::executor::{self, ModelDevice};
use crate::plugin::ffi;
use crate::plugin::image_runs::PlacedRow;
use crate::plugin::model_load::{NvidiaArena, NvidiaSealedModel};
use crate::plugin::models::models;
use crate::plugin::placement;
use crate::plugin::resident_weights::ResidentWeights;
use crate::plugin::serving::{SnapshotCopy, SnapshotGrid, StepEngine};
use crate::tp::{GroupRank, TensorGroup};
use tenta_device::plugin::api::{DeviceSpanApi, TensorSpanApi};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ArtifactRepr, DeviceStageRepr, KvBlockBytesRepr, ModelLoadContextRepr, ModelLoadHandle,
    ModelShapeRepr, MutSliceRepr, PlacementLedgerRepr, PrecisionRoleRepr, SeatContextRepr,
    SliceRepr, TENSOR_SPAN_MAX_RANKS, TensorCompositionRepr, TensorLinkRepr,
    TensorPlacementQueryRepr, TensorPlacementRepr, TensorRankRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{DFlashShape, NanoMtpHead};

/// The most ranks this engine runs a model over: one key/value head of the 27B's four a rank.
pub(crate) const NVIDIA_TENSOR_MAX_RANKS: usize = 4;

fn refused(why: String) -> NvidiaRefusal {
    NvidiaRefusal::NotComputed(why)
}

/// **The weights a tensor group serves**: the dense engine's group cuts the K-quants of its profile by the residency
/// rule's runs; the hybrid engine's group cuts MXFP4 and BF16 tensors by rank, so a hybrid model whose manifest holds
/// K-quant tensors (the Q4_K_M / Q6_K files) is refused when the span is declared, before a byte of weights is written,
/// instead of failing at the seal on its embedding.
///
/// # Errors
/// The refusal names the reason.
pub(crate) fn admit_weights(k_quant: bool, dense: bool) -> NvidiaResult<()> {
    if k_quant && !dense {
        return Err(refused(
            "a tensor group of the hybrid engine over a model with K-quant (Q4_K/Q5_K/Q6_K) tensors: the hybrid \
             group cuts MXFP4 and BF16 tensors by rank and has no K-quant cut (token_embd.weight would fail at the \
             seal); serve this model on one card or in the MXFP4 form"
                .to_owned(),
        ));
    }
    Ok(())
}

/// **The ranks of a `span_tensor`**, held to what this engine runs, before any card is touched: rank zero the
/// loading device's card, every card distinct, one envelope and one compute capability, a group of 2 or 4.
///
/// # Errors
/// Each refusal names its reason.
pub(crate) fn admit_ranks(
    loading: &ModelDevice,
    ranks: &[ModelDevice],
) -> NvidiaResult<Vec<Arc<Card>>> {
    let n = ranks.len();
    if n > NVIDIA_TENSOR_MAX_RANKS {
        return Err(refused(format!(
            "a tensor group of {n} ranks: this engine runs at most {NVIDIA_TENSOR_MAX_RANKS}, one key/value head a rank"
        )));
    }
    if !matches!(n, 2 | 4) {
        return Err(refused(format!(
            "a tensor group of {n} ranks: a rank holds whole pieces of the canonical eight, so 2 or 4"
        )));
    }
    let first = &ranks[0];
    if !Arc::ptr_eq(&first.card, &loading.card) {
        return Err(refused(
            "rank zero is not the card the load was begun on".to_owned(),
        ));
    }
    let capability = first.card.info().compute_capability;
    for (index, rank) in ranks.iter().enumerate() {
        if rank.security != loading.security {
            return Err(refused(format!(
                "rank {index}'s device was opened under another envelope than the load"
            )));
        }
        if rank.card.info().compute_capability != capability {
            return Err(refused(format!(
                "rank {index} is compute capability {:?} and rank zero {capability:?}: one target a group",
                rank.card.info().compute_capability
            )));
        }
        if ranks[..index]
            .iter()
            .any(|earlier| Arc::ptr_eq(&earlier.card, &rank.card))
        {
            return Err(refused(format!(
                "rank {index} names a card an earlier rank runs"
            )));
        }
    }
    Ok(ranks.iter().map(|rank| Arc::clone(&rank.card)).collect())
}

/// **Which of the host's cards runs each rank of a tensor group**: `order[r]` is the index, in the host's list, of the
/// card rank `r` runs on. The pairwise exchange's step at distance `d` joins ranks `r` and `r + d`, the first step
/// (distance 1) carrying half of every partial and the next a quarter. So the cards nearest on the PCI tree (`levels`,
/// [`crate::driver::nvml_topology_levels`]) should meet at the first step: of the orders that keep rank zero on the
/// loading card, the one whose sum of levels at the first step is least, then at the second, and so on. A tie keeps
/// the earlier order, the host's first. A pair, a group whose size is no power of two, and a group whose levels are
/// unknown keep the host's order; the seal asks no levels of a group whose ranks 1.. do not hold alike
/// ([`ranks_alike`]).
///
/// A rank is its shards and its place in the exchange's rank tree, so the order moves which card computes a rank and
/// no bit: the cards of a group are one target. Measured on four 3090s (cards on three host bridges, two sharing one),
/// the first step crossing host bridges at every pair, a 1,024-row reduce-scatter took 712 to 738 us and the gather of
/// its codes 181 us; with the two cards of one bridge at the first step, 542 and 128 us
/// (`evidence/TF-P02-104/nvidia-tp4-rank-order-20261127.md`).
#[must_use]
pub(crate) fn rank_order(ranks: usize, levels: Option<&[Vec<u32>]>) -> Vec<usize> {
    let host: Vec<usize> = (0..ranks).collect();
    let Some(levels) = levels
        .filter(|levels| levels.len() == ranks && levels.iter().all(|row| row.len() == ranks))
    else {
        return host;
    };
    if ranks < 4 || !ranks.is_power_of_two() {
        return host;
    }
    let score = |order: &[usize]| -> Vec<u32> {
        (0..ranks.trailing_zeros())
            .map(|step| {
                let distance = 1usize << step;
                (0..ranks)
                    .filter(|rank| rank & distance == 0)
                    .map(|rank| levels[order[rank]][order[rank | distance]])
                    .sum()
            })
            .collect()
    };
    let mut best = host.clone();
    let mut best_score = score(&host);
    let mut candidate = host;
    // every order of ranks 1.. in lexicographic order after the host's (rank zero stays)
    while next_order(&mut candidate[1..]) {
        let candidate_score = score(&candidate);
        if candidate_score < best_score {
            best_score = candidate_score;
            best.clone_from(&candidate);
        }
    }
    best
}

/// **Whether ranks 1.. of a group hold alike**: the same shape and the same weight bytes each, so any of them may run
/// on any of the cards past the loading one and every figure the host read of the group's placement before the load
/// (`get_tensor_placement`, by its list's order) still holds for the card it named. Where they differ (a head whose
/// rows do not divide evenly), the group keeps the host's order.
#[must_use]
pub(crate) fn ranks_alike(shapes: &[EngineShape], weights: &[u64]) -> bool {
    shapes.len() == weights.len()
        && shapes
            .get(1..)
            .is_some_and(|rest| rest.windows(2).all(|pair| pair[0] == pair[1]))
        && weights
            .get(1..)
            .is_some_and(|rest| rest.windows(2).all(|pair| pair[0] == pair[1]))
}

/// The next order of `items` in lexicographic order, or `false` (and `items` unchanged) after the last.
fn next_order(items: &mut [usize]) -> bool {
    let Some(pivot) = (1..items.len()).rev().find(|&i| items[i - 1] < items[i]) else {
        return false;
    };
    let pivot = pivot - 1;
    let swap = (pivot + 1..items.len())
        .rev()
        .find(|&i| items[i] > items[pivot])
        .unwrap_or(pivot);
    items.swap(pivot, swap);
    items[pivot + 1..].reverse();
    true
}

/// A tensor group as a sealed model holds it: the engine (its ranks the hybrid [`Engine`] or the [`DenseEngine`]), its
/// cards in rank order, the host's index of each rank's card, the limits it was cut with, what each rank read and the
/// links its seal measured.
pub(crate) struct NvidiaTensorGroup<E: GroupRank = Engine> {
    engine: TensorGroup<E>,
    cards: Vec<Arc<Card>>,
    /// `host_ranks[r]`: the index in the host's list of the card rank `r` runs on ([`rank_order`]); every figure the
    /// host reads by rank (a stage's ledger, a link) is answered at the host's index.
    host_ranks: Vec<usize>,
    limits: EngineLimits,
    links: Vec<TensorLinkRepr>,
    /// Whether the group's fence has been told on standard error (once).
    fence_told: bool,
    /// **Whether every rank's pools hold E4M3 codes** (the plan's cache, ADR-0050 amendment of 2026-12-16): its ledgers,
    /// its pool's block bytes and its effective plan say so.
    kv_e4m3: bool,
}

impl NvidiaTensorGroup<crate::stream::NvidiaStreamEngine> {
    /// **The width every rank's QSA attention accumulates in**, `None` where two ranks differ.
    pub(crate) fn stream_split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        self.engine.stream_split_accumulate()
    }
}

impl<E: GroupRank> NvidiaTensorGroup<E> {
    /// Runs a group call; the first call that fences the group says why on standard error (the refusal that crosses
    /// the ABI names only the call: the host sees a lost device and ends the model's requests).
    fn told<T>(
        &mut self,
        call: impl FnOnce(&mut TensorGroup<E>) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        let answer = call(&mut self.engine);
        if !self.fence_told
            && let Some(why) = self.engine.fenced()
        {
            eprintln!("tenta-backend-nvidia {why}");
            self.fence_told = true;
        }
        answer
    }
}

impl NvidiaTensorGroup<crate::stream::NvidiaStreamEngine> {
    /// **The model's suppressed tokens on every rank** (ABI 85): rank zero alone runs the head, the others hold the
    /// mask unread.
    pub(crate) fn set_suppressed(
        &mut self,
        ids: &[u32],
        vocabulary: u32,
    ) -> Result<(), crate::engine::EngineError> {
        for rank in self.engine.ranks_mut() {
            rank.set_suppressed(ids, vocabulary)?;
        }
        Ok(())
    }

    /// The group's rank engines, in rank order.
    pub(crate) fn stream_ranks(&self) -> &[crate::stream::NvidiaStreamEngine] {
        self.engine.rank_engines()
    }

    /// The group's rank engines to change (the decode graph card test's switch).
    #[cfg(test)]
    pub(crate) fn stream_ranks_mut(&mut self) -> &mut [crate::stream::NvidiaStreamEngine] {
        self.engine.ranks_mut()
    }
}

impl NvidiaTensorGroup<DenseEngine> {
    pub(crate) fn set_muse_prompt_precision(&mut self, choice: super::precision::ActivationChoice) {
        let enabled = choice == super::precision::ActivationChoice::MuseGlimmerToken;
        for engine in self.engine.ranks_mut() {
            engine.set_muse_token_prompts(enabled);
        }
    }

    /// **The model's suppressed tokens on every rank** (ABI 85): each rank computes the whole head.
    pub(crate) fn set_suppressed(
        &mut self,
        ids: &[u32],
        vocabulary: u32,
    ) -> Result<(), crate::engine::EngineError> {
        for rank in self.engine.ranks_mut() {
            rank.set_suppressed(ids, vocabulary)?;
        }
        Ok(())
    }

    /// Whether every rank takes the half-probability attention for every row.
    pub(crate) fn half_prompt_attention(&self) -> bool {
        self.engine.has_flash_decode()
    }

    /// The width the ranks' split attention accumulates in; `None` without split attention.
    pub(crate) fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        self.engine.split_accumulate()
    }

    /// Turns the half-probability prompt attention on every rank on or off.
    pub(crate) fn set_half_prompt_attention(&mut self, on: bool) -> Result<(), EngineError> {
        self.engine.set_half_prompt_attention(on)
    }
}

impl NvidiaTensorGroup<Engine> {
    /// **The model's suppressed tokens on every rank** (ABI 85): each rank masks its own block of the vocabulary's
    /// columns, from the first column it holds (the ranks' blocks in rank order, as their picks are joined).
    pub(crate) fn set_suppressed(&mut self, ids: &[u32]) -> Result<(), crate::engine::EngineError> {
        let mut first = 0_u32;
        for rank in self.engine.ranks_mut() {
            rank.set_suppressed(ids, first)?;
            first += rank.head_rows();
        }
        Ok(())
    }

    /// A group as a test builds one from an engine loaded directly.
    #[cfg(test)]
    pub(crate) fn of_engine(
        engine: TensorGroup<Engine>,
        cards: Vec<Arc<Card>>,
        limits: EngineLimits,
    ) -> Self {
        let host_ranks = (0..cards.len()).collect();
        Self {
            engine,
            cards,
            host_ranks,
            limits,
            links: Vec::new(),
            fence_told: false,
            kv_e4m3: false,
        }
    }

    /// The group's engine, as a test reads its ranks.
    #[cfg(test)]
    pub(crate) const fn sharded(&self) -> &TensorGroup<Engine> {
        &self.engine
    }

    /// The group's engine, as a test sets its ranks.
    #[cfg(test)]
    pub(crate) const fn sharded_mut(&mut self) -> &mut TensorGroup<Engine> {
        &mut self.engine
    }

    /// Whether every rank takes the half-probability attention for every row.
    pub(crate) fn half_prompt_attention(&self) -> bool {
        self.engine.half_prompt_attention()
    }

    /// The width the ranks' split attention accumulates in; `None` without split attention.
    pub(crate) fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        self.engine.split_accumulate()
    }

    /// Turns the half-probability prompt attention on every rank on or off.
    pub(crate) fn set_half_prompt_attention(&mut self, on: bool) -> Result<(), EngineError> {
        self.engine.set_half_prompt_attention(on)
    }

    /// [`TensorGroup::<Engine>::spill_blocks`].
    fn spill_blocks(&mut self, moves: &[(u32, u32)]) -> Result<(), EngineError> {
        self.engine.spill_blocks(moves)
    }

    /// [`TensorGroup::<Engine>::enable_streaming`], with the group's own pool cut to the same blocks.
    fn enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
    ) -> Result<(), EngineError> {
        self.engine
            .enable_streaming(total_blocks, ring_slots, part_rows)?;
        self.limits.pool_blocks = total_blocks;
        Ok(())
    }
}

/// **The engine a sealed model steps**: one card's, or a tensor group's.
pub(crate) enum NvidiaResidentEngine {
    Card(Box<Engine>),
    /// The dense llama engine (`amd-dense-native`): one card, no recurrence, no drafter.
    Dense(Box<crate::dense::DenseEngine>),
    /// The whole-input encoder (`amd-qwen3-dense`): no cache, no state, `encode` only.
    Encoder(Box<crate::encoder::NvidiaEncoderEngine>),
    /// The post-norm cross-encoder (`post-norm-encoder`, the Polish reranker): no cache, no state, `encode` only.
    PostNorm(Box<crate::post_norm::NvidiaPostNormEngine>),
    /// The Whisper engine (`whisper-encoder-decoder`): an encoder into a seat's cross region and a cross-attention decoder.
    Whisper(Box<crate::whisper::NvidiaWhisperEngine>),
    /// **VoxCPM2** (`voxcpm2`, ADR-0071): a seated speech model spoken a patch a step through group 51; its seats' keys and
    /// values are blocks of the pool, its stream state a record of `P`.
    VoxCpm2(Box<crate::voxcpm2::VoxEngine>),
    /// **NemoChonk Nano** (`nemochonk-nano`, schedule class 7): seats under the one byte budget on one card, or whole over a
    /// span by layers.
    Nano(Box<crate::plugin::nano::CudaNanoEngine>),
    /// The gated-residual routed engine (`qwen4-exp` version 3 in llama.cpp's form, a `qwen4exp` GGUF): one card.
    Stream(Box<crate::stream::NvidiaStreamEngine>),
    /// The routed engine spanned by layers over several cards (group 23): a counted exception, outside the one
    /// budget; a lone prompt's chunk run crosses its stages as a wavefront.
    StreamSpan(Box<crate::stream::span::NvidiaStreamSpan>),
    /// **The routed stream engine as a tensor group** (design A, ADR-0049 amendment of 2026-12-16): whole experts a rank,
    /// its attention and recurrence by heads, two all-reduces a layer (`crate::tp::stream_group`).
    StreamGroup(Box<NvidiaTensorGroup<crate::stream::NvidiaStreamEngine>>),
    /// The Qwen3-VL vision tower (`qwen3vl-vision-tower`): image windows into a seat's region of rows, no decoder.
    Vision(Box<crate::vision_region::NvidiaVisionEngine>),
    Group(Box<NvidiaTensorGroup>),
    /// A tensor group of the dense engine: Gemma 4's drafter split over its ranks, no image, its pools whole at the cut; its decode steps left on the
    /// cards and its greedy steps chained.
    DenseGroup(Box<NvidiaTensorGroup<DenseEngine>>),
}

/// **The cut a seal takes of a host KV store of `granted` bytes**: [`crate::plugin::placement::kv_host_store_cut`] of
/// every attention layer's keys and values of `block_bytes` past the pool `limits` cut, a seat past the ring stepping the
/// engine's widest step, with the pool's blocks and the store's together. `None`, named on stderr, where the bytes hold no
/// block past the store's spare one (under two blocks of every attention layer): a grant is an offer, and one that holds
/// no block is left untaken (ADR-0069 amendment of 2026-11-25, decision 6).
///
/// # Errors
/// A pool or a step past the address width.
fn store_cut_of_grant(
    granted: u64,
    (layers, block_bytes): (usize, u64),
    limits: &EngineLimits,
    kv_e4m3: bool,
) -> NvidiaResult<Option<(usize, crate::plugin::placement::StreamedCut)>> {
    let Some(cut) = crate::plugin::placement::kv_host_store_cut(
        granted,
        (layers, block_bytes),
        limits.pool_blocks as u64,
        u32::try_from(limits.max_rows).map_err(|_| NvidiaRefusal::TooLarge)?,
        kv_e4m3,
    ) else {
        eprintln!(
            "tenta-backend-nvidia kv_host_store asked={granted} slots=0 cut=\"the bytes hold no block of this model past \
             the store's spare one\""
        );
        return Ok(None);
    };
    let total = usize::try_from(cut.pool_blocks).map_err(|_| NvidiaRefusal::TooLarge)?;
    Ok(Some((total, cut)))
}

/// **Streams the blocks past a sealed engine's pool into a host KV store of at most `granted` bytes** (plan role
/// `kv-host-store`, ABI 50): the pool the workspace cut stays on the card ([`crate::plugin::placement::kv_host_store_cut`]
/// of the engine's pool and widest step), on one card's hybrid engine or every rank of a tensor group, and the store holds
/// the blocks seats spill into it (the ring design note's section 17). Answers the store's slots, the rule the seat
/// pool spills by (every seat keeps the blocks one step can write on the card, `keep`, and a spill moves one split of a
/// row of the whole window at least, `quantum`) and the bytes the take holds: what the store registered on every rank,
/// its spare slot with it (`streamed_host_capacity`, a store the OS cut on one rank counted as that rank registered it),
/// and the staging sets cut beside it ([`crate::plugin::placement::stage_sets_bytes`]), reserved when the tier opens. The store is reserved whole here, and the slots are the ones that
/// registered (a store the OS cut is named on stderr). Where a disk tier of `tier_bytes` will open below the store (one
/// card's engine), the staging sets of its stage window are cut out of the same bytes first
/// ([`crate::plugin::placement::store_cut_beside_stage_sets`]): the store and the sets together stay within the grant.
///
/// **The dense engine takes the store under one byte budget alone** (its spills are the shared room road's copies, and a
/// pool outside the budget spills on the seat pool's own road, which the dense engine has no copy for), with no disk
/// tier and no stage sets. **So does the `Stream` engine** ([`crate::stream::NvidiaStreamEngine::enable_store`]): a slot
/// holds every QSA layer's keys, values and indexer lane (`placement::index_lane_bytes` a layer past the keys and
/// values), the store is read in place, its pool stays the card's count, and its spill rule keeps the blocks of its
/// widest prompt pass on the card (a chunk run's wide word, `NvidiaStreamEngine::widest_word_rows`), not the floor's;
/// its disk tier (role 21) is refused at the plan by name (`placement::STREAM_NO_DISK_TIER`). **An engine that streams
/// nothing, or bytes that hold no block past the store's spare, leave
/// the grant untaken** (`None`, named on stderr, before any effect): the effective plan echoes no store, so the host gives
/// the bytes back to its RAM plan (ADR-0069 amendment of 2026-11-25, decision 6).
///
/// # Errors
/// The engine's refusal.
pub(crate) fn stream_past_the_pool(
    engine: &mut NvidiaResidentEngine,
    granted: u64,
    kv_e4m3: bool,
    one_budget: bool,
    tier_bytes: Option<u64>,
) -> NvidiaResult<Option<(usize, crate::plugin::seats::SpillRule, u64)>> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let (card, total, limits, quantum, registered, taken) = match engine {
        NvidiaResidentEngine::Card(hybrid) => {
            let limits = *hybrid.limits();
            let layers = (hybrid.cached_layers(), hybrid.pool_block_bytes_per_layer());
            let (store_bytes, set_slots) = tier_bytes.map_or((granted, 0), |tier_bytes| {
                crate::plugin::placement::store_cut_beside_stage_sets(
                    granted,
                    layers,
                    tier_bytes,
                    limits.max_blocks as u64,
                )
            });
            let Some((total, cut)) = store_cut_of_grant(store_bytes, layers, &limits, kv_e4m3)?
            else {
                return Ok(None);
            };
            let quantum = hybrid
                .split_blocks_at(
                    limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .map_err(not_computed)?;
            // under one byte budget the rings are records of `P` made where a seat streams ([`ServedModel::reserve_seat`]):
            // a prompt the card holds keeps every byte of `P` for its blocks
            // a ring load stages no more of the tier's blocks than a set holds
            let ring_slots = if set_slots > 0 {
                cut.ring_slots.min(set_slots)
            } else {
                cut.ring_slots
            };
            hybrid
                .enable_streaming(total, ring_slots, cut.part_rows, !one_budget)
                .map_err(not_computed)?;
            hybrid.reserve_stage_sets(set_slots);
            (
                limits.pool_blocks,
                total,
                limits,
                quantum,
                hybrid.store_slots(),
                hybrid.streamed_host_capacity()
                    + crate::plugin::placement::stage_sets_bytes(set_slots, layers.1),
            )
        }
        NvidiaResidentEngine::Group(group) => {
            let limits = group.limits;
            // a tensor group cuts no disk tier: the whole grant is the store's
            let layers = (
                group.engine.cached_layers(),
                group.engine.rank_pool_block_bytes().iter().sum(),
            );
            let Some((total, cut)) = store_cut_of_grant(granted, layers, &limits, kv_e4m3)? else {
                return Ok(None);
            };
            let quantum = group
                .engine
                .split_blocks_at(
                    limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .map_err(not_computed)?;
            group
                .enable_streaming(total, cut.ring_slots, cut.part_rows)
                .map_err(not_computed)?;
            (
                limits.pool_blocks,
                total,
                limits,
                quantum,
                group.engine.store_slots(),
                group.engine.streamed_host_capacity(),
            )
        }
        NvidiaResidentEngine::Dense(dense) if one_budget => {
            let limits = *dense.limits();
            let layers = (
                StepEngine::cached_layers(&**dense),
                2 * dense.pool_block_bytes(),
            );
            let Some((total, cut)) = store_cut_of_grant(granted, layers, &limits, kv_e4m3)? else {
                return Ok(None);
            };
            let quantum = dense
                .stream_attention()
                .split_blocks_at(
                    limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .map_err(not_computed)?;
            // under one byte budget the rings are records of `P`, made where a seat streams
            dense
                .enable_streaming(total, cut.ring_slots, cut.part_rows, false)
                .map_err(not_computed)?;
            (
                limits.pool_blocks,
                total,
                limits,
                quantum,
                dense.kv_stream().store_slots(),
                dense.kv_stream().host_capacity(),
            )
        }
        NvidiaResidentEngine::Stream(stream) if one_budget => {
            let limits = stream.limits;
            // a slot holds every QSA layer's keys and values and, past them, its indexer lane
            let layers = (
                stream.shape.engine.attention_layers(),
                stream.shape.kv_block_bytes() + stream.shape.index_lane_bytes(),
            );
            let Some((total, cut)) = store_cut_of_grant(granted, layers, &limits, kv_e4m3)? else {
                return Ok(None);
            };
            debug_assert_eq!(cut.resident_blocks, limits.pool_blocks as u64);
            // the QSA attention's decode splits a row as the one-row flash decode does
            let quantum = crate::engine::attention_of(&stream._card, &stream.shape.engine, &limits)
                .split_blocks_at(
                    limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .map_err(not_computed)?;
            stream.enable_store(total).map_err(not_computed)?;
            (
                limits.pool_blocks,
                total,
                limits,
                quantum,
                stream.kv.store_slots(),
                stream.kv.host_capacity(),
            )
        }
        _ => {
            let why = match engine {
                NvidiaResidentEngine::Dense(_) => {
                    "a dense pool outside the one byte budget spills on no road the engine copies for"
                }
                NvidiaResidentEngine::Stream(_) => {
                    "a stream pool outside the one byte budget spills on no road the engine copies for"
                }
                _ => "this engine streams no key/value pool",
            };
            eprintln!("tenta-backend-nvidia kv_host_store asked={granted} slots=0 cut=\"{why}\"");
            return Ok(None);
        }
    };
    // the blocks one step can write and one more: the stream engine's widest is a chunk run's wide pass
    let step_rows = match engine {
        NvidiaResidentEngine::Stream(stream) => stream.widest_word_rows(),
        _ => limits.max_rows,
    };
    let rule = crate::plugin::seats::SpillRule {
        keep: step_rows.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize) + 1,
        quantum,
    };
    Ok(Some(((total - card).min(registered), rule, taken)))
}

/// **The served model a seal makes of its engine**: the seat pool over the pool the workspace cut, under the one byte
/// budget `pool_budget` where the workspace names one, and, where the plan grants a host KV store (`store`: its bytes
/// and whether the pool holds E4M3 rows), the engine streaming past its pool and the seat pool spilling into the store.
/// Answers the served model and the bytes of the host store the pool took ([`stream_past_the_pool`]; `None` where it took
/// none): the effective plan echoes the take, not the grant, so the host gives what the cut left back to its RAM plan
/// (ADR-0069 amendment of 2026-11-25, decision 6).
///
/// # Errors
/// As [`ServedModel::new`], [`ServedModel::hold_under_budget`] and [`stream_past_the_pool`].
pub(crate) fn served_for_seal(
    mut engine: NvidiaResidentEngine,
    shape: &crate::engine::EngineShape,
    // the engine's limits, the host's prompt word of one seat, which a ring pool's rings are bound to, and the widest word
    // the host offers a seat where it offers several (the plan's `prompt-pass` `parameters[2]`): the rings are then bound
    // to the widest, every seat standing at the floor until it is seated wider
    (limits, (word_rows, offered)): (&EngineLimits, (u64, Option<u64>)),
    pool_budget: Option<u64>,
    store: Option<(u64, bool)>,
    account_cap: Option<u64>,
    disk: Option<&tenta_pool_runtime::deep_queue::DiskStoreAsk>,
) -> NvidiaResult<(
    crate::plugin::serving::ServedModel<NvidiaResidentEngine>,
    Option<u64>,
)> {
    let spill = store
        .map(|(granted, kv_e4m3)| {
            stream_past_the_pool(
                &mut engine,
                granted,
                kv_e4m3,
                pool_budget.is_some(),
                disk.filter(|_| pool_budget.is_some()).map(|ask| ask.bytes),
            )
        })
        .transpose()?
        .flatten();
    // **the store that is the tier** (one depth, decision 9: a one-memory card with no host store) is the pool's store,
    // given before the pool is cut in extents and held to one region after
    let one_depth = opens_store_as_the_tier(&engine, disk, spill.is_some(), pool_budget.is_some())?;
    let taken = spill.map(|(_, _, bytes)| bytes);
    let mut served = crate::plugin::serving::ServedModel::new(engine, shape, limits)?;
    // the rings bound to the host's word before anything is promised, stored or backed
    let word = |rows: u64| usize::try_from(rows).map_err(|_| NvidiaRefusal::TooLarge);
    served.bind_word(word(offered.unwrap_or(word_rows).max(word_rows))?)?;
    served.offer_floor(word(word_rows)?)?;
    // the store first: a pool with a host store stays on the block limit's road, and one without is cut in extents of the
    // one byte budget (ABI 50) by `hold_under_budget`
    if let Some((slots, rule, _)) = spill {
        served.add_store(slots, rule)?;
        // a lone prompt's chunk run keeps the wide tail; beside another seat a step writes one prompt word (the floor
        // the host cuts a seated prompt by) or one pass at most
        served.narrow_keep_tail(word(word_rows)?.max(limits.max_rows));
    }
    if let Some(ask) = disk.filter(|_| one_depth) {
        served.open_disk_tier(ask)?;
    }
    if let Some(p) = pool_budget {
        served.hold_under_budget(p, account_cap)?;
    }
    // the pass scratch's record, once the budget's account is joined
    served.open_pass_scratch();
    served.hold_the_store_for_one_region()?;
    // the disk tier below the store (ABI 66 role 21), on a pool under the one byte budget with a store
    if let Some(ask) = disk.filter(|_| !one_depth) {
        if pool_budget.is_some() {
            served.open_disk_tier(ask)?;
        } else {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store asked={} slots=0 cut=\"the pool is not under the one byte budget\"",
                ask.bytes
            );
        }
    }
    Ok((served, taken))
}

/// **Whether a seal opens `engine`'s store as the disk tier** (one depth, decision 9): a tier asked (`disk`), no host store
/// (`host_store`) and the one byte budget (`one_budget`), and only then the engine's [`StepEngine::one_depth`], so a load
/// that asks no tier never reads the card's split rule for it.
///
/// # Errors
/// The engine's refusal of [`StepEngine::one_depth`] where a tier is asked.
pub(crate) fn opens_store_as_the_tier<E: StepEngine>(
    engine: &E,
    disk: Option<&tenta_pool_runtime::deep_queue::DiskStoreAsk>,
    host_store: bool,
    one_budget: bool,
) -> NvidiaResult<bool> {
    if disk.is_none() || host_store || !one_budget {
        return Ok(false);
    }
    Ok(engine
        .one_depth()
        .map_err(|error| NvidiaRefusal::NotComputed(error.0))?
        .is_some())
}

/// **Holds each rank's read to its placement**: the bytes a rank read of the sealed arena must be the residency
/// rule's figure for it (`expected`), or the seal is refused naming the rank and its card (`cards`, in rank order).
///
/// # Errors
/// A rank count or a rank's bytes that differ.
pub(crate) fn hold_to_placement(
    read: &[u64],
    expected: &[u64],
    cards: &[String],
) -> NvidiaResult<()> {
    if read.len() != expected.len() {
        return Err(refused(format!(
            "the group loaded {} ranks and its placement answers {}",
            read.len(),
            expected.len()
        )));
    }
    if let Some((rank, (got, want))) = read
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (got, want))| got != want)
    {
        return Err(refused(format!(
            "rank {rank} of the tensor group (card {}) read {got} bytes of weights and its placement answers \
             {want}: the pool would be fitted beside weights the card does not hold",
            cards.get(rank).map_or("unnamed", String::as_str)
        )));
    }
    Ok(())
}

/// **A routed stream group's ranks hold the weights its placement priced**: each rank's weights on its card
/// ([`crate::stream::NvidiaStreamEngine::held_on_card_bytes`]) against its cut's price over the manifest's `tensors`
/// ([`crate::stream::group::RankCut::weight_bytes`], the figure [`stream_tensor_placement`] answered), as
/// [`hold_to_placement`] holds the other groups.
///
/// # Errors
/// A rank the rule refuses or does not price, or a rank whose weights differ from its placement's, by name.
pub(crate) fn stream_group_holds_its_placement<A: NvidiaArena>(
    group: &NvidiaTensorGroup<crate::stream::NvidiaStreamEngine>,
    sealed: &NvidiaSealedModel<A>,
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> NvidiaResult<()> {
    let ranks = group.stream_ranks();
    let expected = (0..ranks.len())
        .map(|rank| {
            let cut = crate::stream::group::RankCut::of(
                &sealed.metadata,
                &sealed.shape,
                rank,
                ranks.len(),
            )
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
            cut.weight_bytes(tensors).ok_or_else(|| {
                refused("a qwen4-exp record the stream engine's cut does not price".to_owned())
            })
        })
        .collect::<NvidiaResult<Vec<u64>>>()?;
    let held: Vec<u64> = ranks
        .iter()
        .map(|rank| rank.held_on_card_bytes().0)
        .collect();
    let names: Vec<String> = group
        .cards
        .iter()
        .map(|card| crate::tp::card_name(card))
        .collect();
    hold_to_placement(&held, &expected, &names)
}

/// The links of `figures` as the ABI carries them, each rank at the host's index (`host_ranks`), in the ABI's pair
/// order: every pair over the peer road, measured at the seal.
fn links_of(figures: &[crate::tp::MeasuredPeerLink], host_ranks: &[usize]) -> Vec<TensorLinkRepr> {
    let mut links: Vec<TensorLinkRepr> = figures
        .iter()
        .map(|link| {
            let (a, b) = (host_ranks[link.rank_a], host_ranks[link.rank_b]);
            TensorLinkRepr {
                struct_size: std::mem::size_of::<TensorLinkRepr>(),
                rank_a: a.min(b) as u32,
                rank_b: a.max(b) as u32,
                road: TensorLinkRepr::ROAD_PEER,
                measured: 1,
                latency_ns: link.latency_ns,
                bytes_per_second: link.bytes_per_second,
            }
        })
        .collect();
    links.sort_by_key(|link| (link.rank_a, link.rank_b));
    links
}

/// **A sealed arena read as a Gemma 4 image** (`crate::dense::Gemma4Source`): span 0 its weights span, span 1 its
/// constants span, each range read in place through the arena's own `read_at` and held inside its span.
struct SealedImage<'a, A: NvidiaArena> {
    arena: &'a A,
    spans: [(u64, u64); 2],
}

impl<A: NvidiaArena> crate::dense::Gemma4Source for SealedImage<'_, A> {
    fn read(
        &self,
        span: u32,
        offset: u64,
        into: &mut [u8],
    ) -> Result<(), crate::engine::EngineError> {
        let (base, length) = *self.spans.get(span as usize).ok_or_else(|| {
            crate::engine::EngineError(format!("a Gemma 4 image holds no span {span}"))
        })?;
        if offset
            .checked_add(into.len() as u64)
            .is_none_or(|end| end > length)
        {
            return Err(crate::engine::EngineError(format!(
                "a read past span {span}"
            )));
        }
        self.arena
            .read_at(base + offset, into)
            .map_err(|refusal| crate::engine::EngineError(format!("the sealed arena: {refusal:?}")))
    }
}

/// **Whether a load of the profile named `name` places its weights in its engine's buffers as they arrive** (its arena
/// its constants alone): every one-card engine cut by [`cut_engine`], Gemma 4's program included; a voice reads a sealed arena.
pub(crate) fn streams(name: &str) -> bool {
    name != crate::plugin::model_load::NVIDIA_VOICE_PROFILE
}

/// **How an engine's tensors are read whole from a load's records** (the whole road's read, and a streamed load's
/// constants): through the weight source, as Whisper's planes and constants, as a tower's (its patch projection the sum
/// of its taps), or as the post-norm encoder's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WholePull {
    Weights,
    Whisper,
    Tower,
    PostNorm,
    /// NemoChonk Nano's tower: its matrices as they are stored, any other tensor as `f32`.
    NanoTower,
    /// A record as its span stores it (Gemma 4's and Muse Glimmer's programs).
    Record,
    /// **The routed stream engine's**: every record as it lies, as a load that places its weights as they arrive hands
    /// them over (its products' and experts' GGUF rows laid by their destination's form, its vectors as stored).
    Stream,
}

impl WholePull {
    /// Tensor `name` of `weights` read whole as its destination pulls it.
    pub(crate) fn read<A: NvidiaArena>(
        self,
        weights: &mut ResidentWeights<'_, A>,
        name: &str,
        pull: crate::weight_fill::Pull,
    ) -> Result<crate::weight_fill::Pulled, EngineError> {
        match self {
            Self::Weights => crate::weight_fill::pull_from(weights, name, pull),
            Self::Whisper => crate::whisper::whisper_pull(weights, name, pull),
            Self::Tower => crate::vision::tower_pull(weights, name, pull),
            Self::PostNorm => crate::vision::pull_tensor(weights, name, pull),
            Self::NanoTower => match pull {
                crate::weight_fill::Pull::Record => weights
                    .record_bytes(name)
                    .map(crate::weight_fill::Pulled::Bytes),
                _ => crate::vision::pull_tensor(weights, name, pull),
            },
            // Gemma 4's program: a vector's values as `f32` (a release's `BF16` widened), a resident matrix laid back
            // from its steps, any other record as it lies
            Self::Record => match pull {
                crate::weight_fill::Pull::F32s => weights
                    .vector_f32_bytes(name)
                    .map(crate::weight_fill::Pulled::Bytes),
                // an affine matrix, a Quark release's MXFP4 matrix or its `BF16` table laid back from its resident steps
                crate::weight_fill::Pull::Affine
                | crate::weight_fill::Pull::Mxfp4
                | crate::weight_fill::Pull::Bf16 => {
                    crate::weight_fill::pull_from(weights, name, pull)
                }
                _ => weights
                    .record_bytes(name)
                    .map(crate::weight_fill::Pulled::Bytes),
            },
            Self::Stream => weights
                .record_bytes(name)
                .map(crate::weight_fill::Pulled::Bytes),
        }
    }
}

/// **Why a sealed model's profile runs on one card only**, by name; `None` for one a tensor group computes.
fn one_card_only<A: NvidiaArena>(sealed: &NvidiaSealedModel<A>) -> Option<&'static str> {
    let name = sealed.profile.name;
    if name == crate::plugin::model_load::NVIDIA_WHISPER_PROFILE {
        Some("the Whisper engine runs on one card; a tensor group of it is not built")
    } else if crate::plugin::model_load::is_tower(name) {
        Some("the vision tower runs on one card; a tensor group of it is not built")
    } else if name == crate::plugin::model_load::NVIDIA_POST_NORM_PROFILE {
        Some("the post-norm encoder runs on one card; a tensor group of it is not built")
    } else if name == crate::plugin::model_load::NVIDIA_VOXCPM2_PROFILE {
        Some("VoxCPM2's engine runs on one card; a tensor group of it is not built")
    } else if crate::plugin::model_load::ENCODER_PROFILE_NAMES.contains(&name) {
        Some("the encoder runs on one card; a tensor group of it is not built")
    } else {
        None
    }
}

/// **The engine of a model on one card, cut before its weights are read** ([`crate::weight_fill::EngineCut`]), and how its
/// tensors are read whole: `sealed` is asked only its records' shapes and its constants. A sealed load fills it from its
/// arena ([`seal_engine`]); a load that places its weights as they arrive fills its constants at once and its weights
/// as they come. Gemma 4 and a tensor group are not cut here. `scratch_floor` is the rows Gemma 4's permanent pass scratch
/// holds where its step buffers grow past them from `P` ([`crate::plugin::placement::pass_scratch_floor`]); `None`
/// holds them whole.
///
/// # Errors
/// What the engine refuses before a weight is read (crossing as `NotComputed` with its message), or a driver refusal.
pub(crate) fn cut_engine<A: NvidiaArena>(
    card: &Arc<Card>,
    sealed: &NvidiaSealedModel<A>,
    limits: EngineLimits,
    state_format: crate::emitter::kernels::recurrence::StateFormat,
    (kv_e4m3, one_budget, scratch_floor, weight_copy, bf16_activations): (
        bool,
        bool,
        Option<usize>,
        u64,
        bool,
    ),
    activation: Option<crate::encoder::Activation>,
    attention: crate::encoder::EncoderAttention,
) -> NvidiaResult<(
    crate::weight_fill::EngineCut<NvidiaResidentEngine>,
    WholePull,
)> {
    let mut weights = ResidentWeights::of(sealed);
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    // **Gemma 4's program**: a half-precision pool, or (the plan's E4M3 cache, sm_121a's builds alone) a pool of E4M3
    // codes, under the one byte budget where the plan names it; its cut reads the image's constants alone (the layers'
    // output scales, the rotary factors), in place, and its records arrive as they lie
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE {
        let source = SealedImage {
            arena: &sealed.arena,
            spans: [sealed.weights_span, sealed.constants_span],
        };
        return crate::dense::DenseEngine::cut_gemma4(
            card,
            &sealed.metadata,
            &source,
            limits,
            (one_budget, scratch_floor),
            None,
            weight_copy,
            (bf16_activations, kv_e4m3),
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Dense(Box::new(engine))),
                WholePull::Record,
            )
        })
        .map_err(not_computed);
    }
    // **Muse Glimmer's program**: one card, a half-precision pool under the one byte budget where the plan names it; its
    // cut reads nothing of the image (every record arrives into its fill: the matrices as one-run planes, the word table
    // as stored, the vectors as `f32`)
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE {
        return crate::dense::DenseEngine::cut_muse_glimmer(
            card,
            &sealed.metadata,
            limits,
            (one_budget, scratch_floor),
            None,
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Dense(Box::new(engine))),
                WholePull::Record,
            )
        })
        .map_err(not_computed);
    }
    // **The `qwen4-exp` stream engine** (a llama.cpp `qwen4exp` GGUF): one card, a half-precision pool, its weights
    // named by their GGUF names and placed as they arrive
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_STREAM_PROFILE {
        return crate::stream::NvidiaStreamEngine::cut(
            card,
            &sealed.metadata,
            &sealed.shape,
            limits,
            state_format,
            (one_budget, kv_e4m3),
            None,
            None,
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Stream(Box::new(engine))),
                WholePull::Stream,
            )
        })
        .map_err(not_computed);
    }
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_WHISPER_PROFILE {
        let speech = sealed.metadata.speech.as_ref().ok_or_else(|| {
            NvidiaRefusal::NotComputed("a Whisper model carries the speech block".to_owned())
        })?;
        if speech.weight_form != tenta_execution_artifact::WEIGHT_FORM_FP16 {
            return Err(NvidiaRefusal::NotComputed(
                "the NVIDIA engine reads fp16 Whisper planes only".to_owned(),
            ));
        }
        let width = |value: u32| value as usize;
        let shape = crate::whisper::NvidiaWhisperShape {
            vocabulary: width(speech.vocabulary),
            audio_context: width(speech.audio_context),
            audio_state: width(speech.audio_state),
            audio_heads: width(speech.audio_heads),
            audio_layers: width(speech.audio_layers),
            text_context: width(speech.text_context),
            text_state: width(speech.text_state),
            text_heads: width(speech.text_heads),
            text_layers: width(speech.text_layers),
            mel_bins: width(speech.mel_bins),
        };
        return crate::whisper::NvidiaWhisperEngine::cut(
            card,
            shape,
            &mut weights,
            limits.seats,
            limits.max_rows,
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Whisper(Box::new(engine))),
                WholePull::Whisper,
            )
        })
        .map_err(not_computed);
    }
    // **VoxCPM2** (ADR-0071): its weights span on the card as the one placement rule lays it, each plane landing where it
    // lies; its products are built once every plane is whole. Half operands are its only GPU road (ADR-0050 amendment of
    // 2026-12-18), so a plan that requires the exact prompt is refused by name before anything is read
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_VOXCPM2_PROFILE {
        // **the load's peak is held to its own price** before anything is allocated: the metadata that prices it
        // ([`crate::voxcpm2::VoxPrice`]) arrives with the constants, so the workspace's plan could not ask it
        let price = crate::voxcpm2::VoxPrice::of(
            &sealed.metadata,
            crate::engine::target_of(card).ok(),
            card.info().integrated,
        )
        .map_err(not_computed)?;
        let report = placement::report(&crate::plugin::card::CardFacts::of_card(card))?;
        let room = report.device_free.saturating_sub(report.driver_headroom);
        let beside = price.weights + price.steps + price.graphs;
        if beside > room {
            return Err(NvidiaRefusal::LoadPeakShort {
                arena: 0,
                beside,
                staging: 0,
                room,
            });
        }
        let target = crate::engine::target_of(card).map_err(not_computed)?;
        let seats = limits.seats;
        let blocks = (limits.pool_blocks, limits.max_blocks);
        return crate::voxcpm2::VoxModel::cut(card, target, &sealed.metadata)
            .map(|cut| {
                (
                    cut.and_then(move |model| {
                        crate::voxcpm2::VoxEngine::new(model, seats, blocks, one_budget)
                            .map(|engine| NvidiaResidentEngine::VoxCpm2(Box::new(engine)))
                    }),
                    WholePull::Record,
                )
            })
            .map_err(not_computed);
    }
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_VISION_PROFILE {
        let vision = sealed.metadata.vision.as_ref().ok_or_else(|| {
            NvidiaRefusal::NotComputed("a vision tower model carries the vision block".to_owned())
        })?;
        let shape = crate::vision::NvidiaVisionShape::of(vision).map_err(not_computed)?;
        let max_patches = usize::try_from(vision.max_patches()).map_err(|_| {
            NvidiaRefusal::NotComputed("the tower's window is past the host".into())
        })?;
        return crate::vision_region::NvidiaVisionEngine::cut(
            card,
            shape,
            limits.seats,
            max_patches,
            limits.pool_blocks,
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Vision(Box::new(engine))),
                WholePull::Tower,
            )
        })
        .map_err(not_computed);
    }
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_NANO_TOWER_PROFILE {
        let shape =
            crate::nano_vision::NanoVisionShape::of(&sealed.metadata).map_err(not_computed)?;
        return crate::nano_vision::cut(card, shape, (limits.seats, limits.pool_blocks))
            .map(|cut| {
                (
                    cut.map(|engine| NvidiaResidentEngine::Vision(Box::new(engine))),
                    WholePull::NanoTower,
                )
            })
            .map_err(not_computed);
    }
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_POST_NORM_PROFILE {
        let block = sealed.metadata.post_norm.as_ref().ok_or_else(|| {
            NvidiaRefusal::NotComputed("a post-norm model carries the post-norm block".to_owned())
        })?;
        let shape = crate::post_norm::NvidiaPostNormShape::of(block).map_err(not_computed)?;
        return crate::post_norm::NvidiaPostNormEngine::cut(card, shape, shape.pass_rows())
            .map(|cut| {
                (
                    cut.map(|engine| NvidiaResidentEngine::PostNorm(Box::new(engine))),
                    WholePull::PostNorm,
                )
            })
            .map_err(not_computed);
    }
    if crate::plugin::model_load::ENCODER_PROFILE_NAMES.contains(&sealed.profile.name) {
        let encoder_shape = encoder_shape_of(
            sealed.profile.name,
            &sealed.shape,
            &sealed.metadata,
            limits.max_blocks,
            attention,
        )?;
        return crate::encoder::NvidiaEncoderEngine::cut(
            card,
            &encoder_shape,
            &mut weights,
            activation.unwrap_or(crate::encoder::Activation::Half),
            attention,
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Encoder(Box::new(engine))),
                WholePull::Weights,
            )
        })
        .map_err(not_computed);
    }
    if sealed.shape.is_dense() {
        return crate::dense::DenseEngine::cut(
            card,
            &sealed.shape.dense(),
            &mut weights,
            limits,
            None,
            (kv_e4m3, one_budget),
        )
        .map(|cut| {
            (
                cut.map(|engine| NvidiaResidentEngine::Dense(Box::new(engine))),
                WholePull::Weights,
            )
        })
        .map_err(not_computed);
    }
    Engine::cut(
        card,
        &sealed.shape,
        &mut weights,
        (limits, None),
        state_format,
        (kv_e4m3, one_budget),
    )
    .map(|cut| {
        (
            cut.map(|engine| NvidiaResidentEngine::Card(Box::new(engine))),
            WholePull::Weights,
        )
    })
    .map_err(not_computed)
}

#[allow(clippy::too_many_arguments)]
/// **The engine of a sealed model, its weights read whole from the sealed arena**: on `card` alone ([`cut_engine`],
/// then filled), or, when the load was spanned, a tensor group over `group`'s cards (the host's list, rank zero `card`),
/// its ranks placed on the cards by [`rank_order`] and named on standard error, each rank built from its shards of the
/// sealed arena, held to its placement, and every link timed. A dense model's group cuts its ranks by `group`'s
/// residency model of the manifest, which its span read ([`seal_dense_group`]).
///
/// # Errors
/// What the engine refuses (crossing as `NotComputed` with its message), a rank that read another figure than its
/// placement, or a driver refusal while timing the links.
pub(crate) fn seal_engine<A: NvidiaArena>(
    card: &Arc<Card>,
    group: Option<(
        &[Arc<Card>],
        Option<&tenta_tensor_parallel::residency::ShardModel>,
    )>,
    sealed: &NvidiaSealedModel<A>,
    limits: EngineLimits,
    state_format: crate::emitter::kernels::recurrence::StateFormat,
    kv_e4m3: bool,
    (one_budget, scratch_floor, weight_copy, bf16_activations): (bool, Option<usize>, u64, bool),
    exchange_wire: Option<crate::tp::ExchangeWire>,
    activation: Option<crate::encoder::Activation>,
    attention: crate::encoder::EncoderAttention,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let Some((cards, dense_model)) = group else {
        let (cut, pull) = cut_engine(
            card,
            sealed,
            limits,
            state_format,
            (
                kv_e4m3,
                one_budget,
                scratch_floor,
                weight_copy,
                bf16_activations,
            ),
            activation,
            attention,
        )?;
        let mut weights = ResidentWeights::of(sealed);
        return cut
            .filled_with(&mut |name, wanted| pull.read(&mut weights, name, wanted))
            .map_err(not_computed);
    };
    if let Some(why) = one_card_only(sealed) {
        return Err(NvidiaRefusal::NotComputed(why.to_owned()));
    }
    if one_budget {
        return Err(NvidiaRefusal::NotComputed(
            "the one-budget pool is built for one card; a tensor group of it is not built (the per-rank ledgers are the 3090's)"
                .to_owned(),
        ));
    }
    // **The routed stream engine's group** (design A): whole experts a rank, its heads by the shared rule
    if sealed.profile.name == crate::plugin::model_load::NVIDIA_STREAM_PROFILE {
        return seal_stream_group(
            cards,
            sealed,
            (limits, kv_e4m3),
            state_format,
            exchange_wire,
        );
    }
    if sealed.shape.is_dense() {
        let model = dense_model.ok_or_else(|| {
            refused(
                "a dense tensor group's seal reads the residency model its span read, and this load's span read none"
                    .to_owned(),
            )
        })?;
        // **Gemma 4's text program on the dense engine** (profile kind 16): its ranks cut by the layered rule
        if sealed.profile.name == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE {
            return seal_gemma4_group(cards, sealed, model, limits, exchange_wire, kv_e4m3);
        }
        // **Muse Glimmer's text program on the dense engine** (profile kind 18): its ranks cut by the layered rule, a
        // half-precision pool on every rank
        if sealed.profile.name == crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE {
            if kv_e4m3 {
                return Err(refused(placement::MUSE_GLIMMER_HALF_POOL.to_owned()));
            }
            return seal_muse_glimmer_group(cards, sealed, model, limits, exchange_wire);
        }
        return seal_dense_group(cards, sealed, model, limits, exchange_wire, kv_e4m3);
    }
    let mut weights = ResidentWeights::of(sealed);
    let expected =
        crate::tp::rank_weight_bytes(&sealed.shape, cards.len()).map_err(not_computed)?;
    let shapes = crate::tp::rank_shapes(&sealed.shape, cards.len()).map_err(not_computed)?;
    let (host_ranks, names) = placed_ranks(cards, &shapes, &expected);
    let cards: Vec<Arc<Card>> = host_ranks
        .iter()
        .map(|&host| Arc::clone(&cards[host]))
        .collect();
    let cards = &cards[..];
    let engine = TensorGroup::<Engine>::from_source(
        cards,
        sealed.shape,
        &mut weights,
        limits,
        None,
        exchange_wire,
        kv_e4m3,
    )
    .map_err(not_computed)?;
    hold_to_placement(engine.loaded_weight_bytes(), &expected, &names)?;
    let links = links_of(
        &crate::tp::measure_links(cards).map_err(not_computed)?,
        &host_ranks,
    );
    Ok(NvidiaResidentEngine::Group(Box::new(NvidiaTensorGroup {
        engine,
        cards: cards.to_vec(),
        host_ranks,
        limits,
        links,
        fence_told: false,
        kv_e4m3,
    })))
}

/// **A dense model's tensor group, sealed** ([`seal_engine`]): its ranks placed on `cards` by [`rank_order`], each cut by
/// the residency rule's `model` of the manifest (`crate::tp::TensorGroup::<DenseEngine>::from_source`) from the sealed
/// arena's weights span, read in place, its bytes held to the rule's ranges and to its placement, and every link timed.
///
/// # Errors
/// What the group refuses (an attention the rule keeps whole is refused by name), a rank that read another figure than
/// its placement, or a driver refusal.
fn seal_dense_group<A: NvidiaArena>(
    cards: &[Arc<Card>],
    sealed: &NvidiaSealedModel<A>,
    model: &tenta_tensor_parallel::residency::ShardModel,
    limits: EngineLimits,
    exchange_wire: Option<crate::tp::ExchangeWire>,
    kv_e4m3: bool,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let ranks = cards.len();
    let cuts = (0..ranks)
        .map(|rank| crate::tp::DenseCut::of(model, rank, ranks))
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let expected = cuts
        .iter()
        .map(crate::tp::DenseCut::rank_weight_bytes)
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let shapes = cuts
        .iter()
        .map(|cut| {
            cut.rank_shape(&sealed.shape.dense())
                .map(|(shape, _)| EngineShape::of_dense(&shape))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let (host_ranks, names) = placed_ranks(cards, &shapes, &expected);
    let cards: Vec<Arc<Card>> = host_ranks
        .iter()
        .map(|&host| Arc::clone(&cards[host]))
        .collect();
    let (base, length) = sealed.weights_span;
    let read = |at: u64, out: &mut [u8]| -> Result<(), EngineError> {
        if at
            .checked_add(out.len() as u64)
            .is_none_or(|end| end > length)
        {
            return Err(EngineError("a read past the weights span".into()));
        }
        sealed
            .arena
            .read_at(base + at, out)
            .map_err(|refusal| EngineError(format!("the sealed arena: {refusal:?}")))
    };
    let weights = crate::tp::DenseWeights {
        model,
        records: &sealed.metadata.sources,
        read: &read,
    };
    let engine = TensorGroup::<DenseEngine>::from_source(
        &cards,
        sealed.shape,
        &weights,
        &mut ResidentWeights::of(sealed),
        (limits, None),
        exchange_wire,
        kv_e4m3,
    )
    .map_err(not_computed)?;
    hold_to_placement(engine.loaded_weight_bytes(), &expected, &names)?;
    let links = links_of(
        &crate::tp::measure_links(&cards).map_err(not_computed)?,
        &host_ranks,
    );
    Ok(NvidiaResidentEngine::DenseGroup(Box::new(
        NvidiaTensorGroup {
            engine,
            cards,
            host_ranks,
            limits,
            links,
            fence_told: false,
            kv_e4m3,
        },
    )))
}

/// **A Gemma 4 model's tensor group, sealed** ([`seal_engine`]): its ranks placed on `cards` by [`rank_order`], each cut by
/// the residency rule's layered cut of `model` (`crate::tp::gemma4_group`) from the sealed arena read in place as the
/// image's two spans, its bytes held to the rule's ranges and to its placement, and every link timed. Every rank's pool
/// is laid out by its own rows' lanes (`crate::tp::gemma4_group::rank_lanes`), one for every rank.
///
/// # Errors
/// What the group refuses (a layer the rule keeps whole, an unaligned share, each by name), a rank that read another
/// figure than its placement, or a driver refusal.
fn seal_gemma4_group<A: NvidiaArena>(
    cards: &[Arc<Card>],
    sealed: &NvidiaSealedModel<A>,
    model: &tenta_tensor_parallel::residency::ShardModel,
    limits: EngineLimits,
    exchange_wire: Option<crate::tp::ExchangeWire>,
    kv_e4m3: bool,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let ranks = cards.len();
    let cuts = (0..ranks)
        .map(|rank| {
            crate::tp::layered_group::LayeredRankCut::of(model, &sealed.metadata, rank, ranks)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let expected = cuts
        .iter()
        .map(crate::tp::layered_group::LayeredRankCut::rank_weight_bytes)
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let shapes =
        cuts.iter()
            .map(|cut| {
                let metadata = cut.metadata();
                let block = metadata.gemma4.as_ref().ok_or_else(|| {
                    refused("a Gemma 4 rank's metadata carries no block".to_owned())
                })?;
                placement::gemma4_engine_of(&metadata.shape, block)
            })
            .collect::<NvidiaResult<Vec<_>>>()?;
    let (host_ranks, names) = placed_ranks(cards, &shapes, &expected);
    let cards: Vec<Arc<Card>> = host_ranks
        .iter()
        .map(|&host| Arc::clone(&cards[host]))
        .collect();
    let source = SealedImage {
        arena: &sealed.arena,
        spans: [sealed.weights_span, sealed.constants_span],
    };
    let engine = TensorGroup::<DenseEngine>::from_gemma4(
        &cards,
        &sealed.metadata,
        &source,
        model,
        limits,
        exchange_wire,
        kv_e4m3,
    )
    .map_err(not_computed)?;
    hold_to_placement(engine.loaded_weight_bytes(), &expected, &names)?;
    eprintln!(
        "tenta-backend-nvidia gemma4_group ranks={ranks} attention={} cache={} weights_held={}",
        if engine.table_block_positions() > crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize {
            "sequence-slices"
        } else if engine.replicates_key_heads() {
            crate::tp::gemma4_group::GEMMA4_REPLICATED_LAYOUT
        } else {
            "key-heads"
        },
        if kv_e4m3 { "e4m3" } else { "f16" },
        engine
            .weights_on_cards()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let links = links_of(
        &crate::tp::measure_links(&cards).map_err(not_computed)?,
        &host_ranks,
    );
    Ok(NvidiaResidentEngine::DenseGroup(Box::new(
        NvidiaTensorGroup {
            engine,
            cards,
            host_ranks,
            limits,
            links,
            fence_told: false,
            kv_e4m3,
        },
    )))
}

/// **A Muse Glimmer model's tensor group, sealed** ([`seal_engine`]): its ranks placed on `cards` by [`rank_order`], each
/// cut by the residency rule's layered cut of `model` (`crate::tp::layered_group::LayeredRankCut`) from the sealed arena
/// read in place as the image's two spans, its engine `DenseEngine::cut_muse_glimmer` at its place, its bytes held to the
/// rule's ranges and to its placement, and every link timed.
///
/// # Errors
/// What the group refuses (an unsupported gather or partition), a rank that
/// read another figure than its placement, or a driver refusal.
fn seal_muse_glimmer_group<A: NvidiaArena>(
    cards: &[Arc<Card>],
    sealed: &NvidiaSealedModel<A>,
    model: &tenta_tensor_parallel::residency::ShardModel,
    limits: EngineLimits,
    exchange_wire: Option<crate::tp::ExchangeWire>,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let ranks = cards.len();
    let block = sealed.metadata.muse_glimmer.as_ref().ok_or_else(|| {
        refused("a Muse Glimmer model's metadata carries no Muse Glimmer block".to_owned())
    })?;
    let cuts = (0..ranks)
        .map(|rank| {
            crate::tp::layered_group::LayeredRankCut::of(model, &sealed.metadata, rank, ranks)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let expected = cuts
        .iter()
        .map(crate::tp::layered_group::LayeredRankCut::rank_weight_bytes)
        .collect::<Result<Vec<_>, _>>()
        .map_err(not_computed)?;
    let shapes = cuts
        .iter()
        .enumerate()
        .map(|(rank, cut)| {
            let share = crate::dense::muse_glimmer::MuseGlimmerShare::of(block, ranks, rank)
                .map_err(not_computed)?;
            placement::muse_glimmer_rank_engine(&cut.metadata().shape, block, &share)
        })
        .collect::<NvidiaResult<Vec<_>>>()?;
    let (host_ranks, names) = placed_ranks(cards, &shapes, &expected);
    let cards: Vec<Arc<Card>> = host_ranks
        .iter()
        .map(|&host| Arc::clone(&cards[host]))
        .collect();
    let source = SealedImage {
        arena: &sealed.arena,
        spans: [sealed.weights_span, sealed.constants_span],
    };
    let engine = TensorGroup::<DenseEngine>::from_muse_glimmer(
        &cards,
        &sealed.metadata,
        &source,
        model,
        limits,
        exchange_wire,
    )
    .map_err(not_computed)?;
    hold_to_placement(engine.loaded_weight_bytes(), &expected, &names)?;
    eprintln!(
        "tenta-backend-nvidia muse_glimmer_group ranks={ranks} attention={} cache=f16 weights_held={}",
        if tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks) > 1 {
            "grid"
        } else {
            "key-heads"
        },
        engine
            .weights_on_cards()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let links = links_of(
        &crate::tp::measure_links(&cards).map_err(not_computed)?,
        &host_ranks,
    );
    Ok(NvidiaResidentEngine::DenseGroup(Box::new(
        NvidiaTensorGroup {
            engine,
            cards,
            host_ranks,
            limits,
            links,
            fence_told: false,
            kv_e4m3: false,
        },
    )))
}

/// **The routed stream engine's tensor group, sealed** ([`seal_engine`], design A of the ADR-0049 amendment of
/// 2026-12-16): rank `r` on the host's card `r`, each cut by the shared rule
/// (`tenta_tensor_parallel::residency::StreamGroupShape`) and filled from the sealed arena, a piece's runs read in place
/// (`ResidentWeights::record_piece`) and a whole record as it lies; its bytes held to its placement
/// ([`crate::stream::group::RankCut::weight_bytes`]) and every link timed.
///
/// # Errors
/// What the rule or a rank's engine refuses (by name), a rank that read another figure than its placement, or a driver
/// refusal.
fn seal_stream_group<A: NvidiaArena>(
    cards: &[Arc<Card>],
    sealed: &NvidiaSealedModel<A>,
    (limits, kv_e4m3): (EngineLimits, bool),
    state_format: crate::emitter::kernels::recurrence::StateFormat,
    exchange_wire: Option<crate::tp::ExchangeWire>,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    let ranks = cards.len();
    let free_of = |card: &Arc<Card>| {
        placement::report(&crate::plugin::card::CardFacts::of_card(card))
            .map_or(0, |r| r.device_free)
    };
    let free_before: Vec<u64> = cards.iter().map(free_of).collect();
    let mut weights = ResidentWeights::of(sealed);
    let engine = TensorGroup::<crate::stream::NvidiaStreamEngine>::from_stream(
        cards,
        &sealed.metadata,
        &sealed.shape,
        (limits, state_format, kv_e4m3),
        exchange_wire,
        &mut |cut, name, wanted| match cut.piece(name) {
            Some(piece) => weights
                .record_piece(name, piece)
                .map(crate::weight_fill::Pulled::Bytes),
            None => WholePull::Stream.read(&mut weights, name, wanted),
        },
    )
    .map_err(not_computed)?;
    let held: Vec<u64> = engine
        .rank_engines()
        .iter()
        .map(|rank| rank.held_on_card_bytes().0)
        .collect();
    // each rank's card bytes the seal took against what its placement priced (its steps and the wide tails it mapped)
    for (at, rank) in engine.rank_engines().iter().enumerate() {
        let priced = crate::stream::stage_working_parts(&rank.shape, &rank.limits, 4, false);
        eprintln!(
            "tenta-backend-nvidia stream_group rank={at} used={} weights={} steps={} tails={} priced_scratch={}",
            free_before[at].saturating_sub(free_of(&cards[at])),
            rank.held_on_card_bytes().0,
            rank.held_on_card_bytes().1,
            rank.tails.mapped_past_the_floor(),
            priced.pass_scratch.iter().sum::<u64>(),
        );
    }
    let host_ranks: Vec<usize> = (0..ranks).collect();
    let names: Vec<String> = cards
        .iter()
        .map(|card| crate::tp::card_name(card))
        .collect();
    eprintln!(
        "tenta-backend-nvidia stream_group ranks={ranks} cards={} weights_held={} wire={:?}",
        names.join(","),
        held.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        engine.exchange_wire()
    );
    let links = links_of(
        &crate::tp::measure_links(cards).map_err(not_computed)?,
        &host_ranks,
    );
    Ok(NvidiaResidentEngine::StreamGroup(Box::new(
        NvidiaTensorGroup {
            engine,
            cards: cards.to_vec(),
            host_ranks,
            limits,
            links,
            fence_told: false,
            kv_e4m3,
        },
    )))
}

/// **Which card each rank of a group runs on** ([`rank_order`], over the PCI levels where ranks 1.. hold alike) and the
/// cards' names in rank order, said on standard error.
fn placed_ranks(
    cards: &[Arc<Card>],
    shapes: &[EngineShape],
    expected: &[u64],
) -> (Vec<usize>, Vec<String>) {
    let levels = ranks_alike(shapes, expected)
        .then(|| {
            crate::driver::nvml_topology_levels(
                &cards
                    .iter()
                    .map(|card| {
                        let info = card.info();
                        (info.pci_domain, info.pci_bus, info.pci_device)
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .flatten();
    let host_ranks = rank_order(cards.len(), levels.as_deref());
    let names: Vec<String> = host_ranks
        .iter()
        .map(|&host| crate::tp::card_name(&cards[host]))
        .collect();
    eprintln!(
        "tenta-backend-nvidia tensor_ranks order={} cards={}",
        host_ranks
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        names.join(",")
    );
    (host_ranks, names)
}

impl NvidiaResidentEngine {
    /// What the model is composed as (group 26).
    pub(crate) fn composition(&self) -> TensorCompositionRepr {
        match self {
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::Vision(_) => crate::plugin::composition::of_one_card(),
            // every card has the cache of its own slice of the positions, as its placement answers
            Self::Nano(engine) => match engine.group_ranks() {
                Some(ranks) => TensorCompositionRepr {
                    layout: TensorPlacementRepr::LAYOUT_GRID,
                    slices: ranks as u32,
                    ..crate::plugin::composition::of_group(
                        ranks as u32,
                        tenta_core_types::ModelShape::nemochonk_nano().hidden as u32,
                        crate::tp::ExchangeWire::F32,
                    )
                },
                None => crate::plugin::composition::of_one_card(),
            },
            Self::StreamGroup(group) => crate::plugin::composition::of_group(
                group.engine.ranks() as u32,
                group.engine.shape().hidden,
                group.engine.exchange_wire(),
            ),
            Self::Group(group) => crate::plugin::composition::of_group(
                group.engine.ranks() as u32,
                group.engine.shape().hidden,
                group.engine.exchange_wire(),
            ),
            // a group whose widest kind is cut in sequence slices is laid out as a grid of its key-head groups over its
            // slices (a group that cuts its kinds differently answers its widest kind's cut, the 12B's key heads); a
            // group whose every rank caches every key head (Gemma 4's query heads over a replicated key head) whole, as
            // its placement answers ([`gemma4_tensor_placement`])
            Self::DenseGroup(group) => {
                let ranks = group.engine.ranks() as u32;
                let slices = group.engine.widest_slices() as u32;
                let (layout, key_groups) = if slices > 1 {
                    (TensorPlacementRepr::LAYOUT_GRID, ranks / slices)
                } else if group.engine.replicates_key_heads() {
                    (TensorPlacementRepr::LAYOUT_WHOLE, 1)
                } else {
                    (TensorPlacementRepr::LAYOUT_KEY_HEADS, 1)
                };
                TensorCompositionRepr {
                    layout,
                    key_groups,
                    slices: slices.max(1),
                    ..crate::plugin::composition::of_group(
                        ranks,
                        group.engine.shape().hidden,
                        group.engine.exchange_wire(),
                    )
                }
            }
        }
    }

    /// What the exchange of a tensor group carries; `None` for one card.
    pub(crate) fn exchange_wire(&self) -> Option<crate::tp::ExchangeWire> {
        match self {
            Self::Group(group) => Some(group.engine.exchange_wire()),
            Self::DenseGroup(group) => Some(group.engine.exchange_wire()),
            Self::StreamGroup(group) => Some(group.engine.exchange_wire()),
            _ => None,
        }
    }

    /// The links the seal measured: none for one card.
    pub(crate) fn links(&self) -> &[TensorLinkRepr] {
        match self {
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Nano(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::Vision(_) => &[],
            Self::Group(group) => &group.links,
            Self::DenseGroup(group) => &group.links,
            Self::StreamGroup(group) => &group.links,
        }
    }

    /// **Stage `stage`'s ledger** (group 23): the rank on the host's card `stage` of a group (ranks 1.. hold alike,
    /// [`ranks_alike`], so it holds the host's rank `stage`'s placement), over its own shape, the weights it read and its
    /// card; `None` for a one-card model (whose one stage is the model's own ledger) or a stage past the group.
    ///
    /// # Errors
    /// A figure past 64 bits or a card that reports no memory.
    pub(crate) fn rank_ledger(&self, stage: u32) -> NvidiaResult<Option<PlacementLedgerRepr>> {
        match self {
            Self::Group(group) => group.rank_ledger(
                stage,
                |rank| {
                    group
                        .engine
                        .rank_shape(rank)
                        .map_err(|error| refused(error.0))
                },
                // a hybrid rank's weights as its card holds them (less the embedding it keeps in host memory), the
                // figure its placement answers
                &group
                    .engine
                    .rank_shape(0)
                    .map(|shape| crate::tp::host_kept_embedding(&shape))
                    .map(|kept| {
                        group
                            .engine
                            .loaded_weight_bytes()
                            .iter()
                            .map(|bytes| bytes.saturating_sub(kept))
                            .collect::<Vec<_>>()
                    })
                    .map_err(|error| refused(error.0))?,
            ),
            // a dense rank's weights as its card holds them, the figure its placement answers
            Self::DenseGroup(group) => group.rank_ledger(
                stage,
                |rank| {
                    group
                        .engine
                        .rank_shapes()
                        .get(rank)
                        .copied()
                        .ok_or_else(|| refused(format!("no rank {rank}")))
                },
                &group.engine.weights_on_cards(),
            ),
            // a group's rank: its own weights, step buffers and pool share on its card, its exchange and its indexer lanes
            // (whole on every rank: a selection index, not the attention's keys and values)
            Self::StreamGroup(group) => {
                let Some(rank) = group
                    .host_ranks
                    .iter()
                    .position(|&host| host == stage as usize)
                else {
                    return Ok(None);
                };
                let Some(engine) = group.engine.rank_engines().get(rank) else {
                    return Ok(None);
                };
                let report =
                    placement::report(&crate::plugin::card::CardFacts::of_card(&engine._card))?;
                let (weights, steps) = engine.held_on_card_bytes();
                let steps = steps.saturating_add(engine.tails.mapped_past_the_floor());
                let lanes =
                    engine.shape.stage_attention_layers() as u64 * engine.shape.index_lane_bytes();
                let exchange = crate::tp::stream_exchange_bytes(
                    &engine.shape.engine,
                    &engine.limits,
                    group.engine.ranks(),
                );
                crate::plugin::seats::ledger_of(
                    (
                        StepEngine::pool_block_bytes(engine)
                            .unwrap_or(0)
                            .saturating_add(lanes),
                        engine.limits.pool_blocks as u64,
                    ),
                    steps.saturating_add(exchange),
                    weights,
                    report.device_total,
                    report.device_free,
                )
                .map(Some)
            }
            // a span's stage: its own weights, step buffers and pool share on its card, the tails it mapped for good, its
            // inbox and its indexer lanes (a block's lane on every QSA layer of the stage, outside a pool block's price)
            Self::StreamSpan(span) => {
                let beside = span.stage_beside(stage as usize);
                let Some(stage) = span.stages().get(stage as usize) else {
                    return Ok(None);
                };
                let report =
                    placement::report(&crate::plugin::card::CardFacts::of_card(&stage._card))?;
                let (weights, steps) = stage.held_on_card_bytes();
                let lanes =
                    stage.shape.stage_attention_layers() as u64 * stage.shape.index_lane_bytes();
                crate::plugin::seats::ledger_of(
                    (
                        StepEngine::pool_block_bytes(stage)
                            .unwrap_or(0)
                            .saturating_add(lanes),
                        stage.limits.pool_blocks as u64,
                    ),
                    steps.saturating_add(beside),
                    weights,
                    report.device_total,
                    report.device_free,
                )
                .map(Some)
            }
            Self::Nano(engine) => engine.stage_ledger(stage as usize),
            _ => Ok(None),
        }
    }
}

impl<E: GroupRank> NvidiaTensorGroup<E> {
    /// **Stage `stage`'s ledger** ([`NvidiaResidentEngine::rank_ledger`]): the rank on the host's card `stage`, over its own
    /// shape (`shape_of`), its weights (`weights`, in rank order) and its card; `None` for a stage past the group.
    ///
    /// # Errors
    /// A figure past 64 bits or a card that reports no memory.
    fn rank_ledger(
        &self,
        stage: u32,
        shape_of: impl Fn(usize) -> NvidiaResult<EngineShape>,
        weights: &[u64],
    ) -> NvidiaResult<Option<PlacementLedgerRepr>> {
        let Some(rank) = self
            .host_ranks
            .iter()
            .position(|&host| host == stage as usize)
        else {
            return Ok(None);
        };
        let (Some(card), Some(weights)) = (self.cards.get(rank), weights.get(rank)) else {
            return Ok(None);
        };
        let shape = shape_of(rank)?;
        let report = placement::report(&crate::plugin::card::CardFacts::of_card(card))?;
        crate::plugin::seats::placement_ledger_in(
            &shape,
            &self.limits,
            *weights,
            report.device_total,
            report.device_free,
            self.kv_e4m3,
            4,
        )
        .map(Some)
    }
}

/// **The rows one verify call takes on Gemma 4's and Muse Glimmer's dense programs on one card** (ABI 84): the serving
/// pass ceiling.
pub(crate) const DENSE_GEMMA4_VERIFY_CALL_ROWS: usize =
    tenta_device::plugin::repr::SPECULATIVE_VERIFY_MOST_ROWS as usize;

impl StepEngine for NvidiaResidentEngine {
    /// **Gemma 4's dense program on one card verifies up to 128 rows in one call** (ABI 84, ADR-0013 amendment of
    /// 2026-12-15): eight seats' sixteen rows run as one pass where they ran as two of 64, each row its plain step's bits
    /// (`tests/gemma4_step.rs`). Muse Glimmer's program on one card the same (`tests/muse_glimmer_step.rs`: a verify's
    /// rows are its solo decode's bits in a pass of 128). Every other engine, the dense tensor group's included, keeps
    /// the default.
    fn verify_call_rows(&self) -> usize {
        match self {
            Self::Dense(engine) if engine.runs_gemma4() || engine.runs_muse_glimmer() => {
                DENSE_GEMMA4_VERIFY_CALL_ROWS
            }
            _ => crate::engine::VERIFY_PASS_ROWS,
        }
    }

    /// [`crate::plugin::placement::prompt_cut_grid`] of the program this engine runs.
    fn prompt_cut_grid(&self) -> u64 {
        crate::plugin::placement::prompt_cut_grid(match self {
            Self::Dense(engine) => engine.runs_gemma4(),
            Self::DenseGroup(group) => group.engine.runs_gemma4(),
            _ => false,
        })
    }

    fn pass_over_drafter(&mut self, on: bool) {
        if let Self::Card(engine) = self {
            engine.set_pass_over(on);
        }
    }

    fn prompt_ends_at(&mut self, slot: usize, end: u64) {
        if let Self::Nano(engine) = self {
            StepEngine::prompt_ends_at(&mut **engine, slot, end);
        }
    }

    fn supports_images(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::supports_images(&**engine),
            Self::Nano(engine) => StepEngine::supports_images(&**engine),
            Self::Group(_) => true,
            _ => false,
        }
    }

    fn region_pooled(&self) -> bool {
        matches!(self, Self::Vision(_))
    }

    fn pool_block_bytes(&self) -> Option<u64> {
        match self {
            Self::Vision(engine) => StepEngine::pool_block_bytes(&**engine),
            // the block holds each sparse layer's index row beside its keys and values
            Self::Nano(engine) => StepEngine::pool_block_bytes(&**engine),
            // the stream engine's block holds each QSA layer's indexer lane beside its keys and values
            Self::Stream(engine) => StepEngine::pool_block_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::pool_block_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::pool_block_bytes(&engine.engine),
            // a block of the one pool is held on every card, each rank's lane block of its own rows: a replicated key
            // head's whole on each, a share's half, and the 12B's sliding half beside its full kind's one key head whole
            // (its rank's lane block the model's own bytes), so the pool's bytes are the ranks' sum, never the model's
            Self::DenseGroup(group) => group
                .engine
                .rank_shapes()
                .iter()
                .map(|shape| crate::plugin::seats::pool_block_bytes_in(shape, group.kv_e4m3))
                .sum::<NvidiaResult<u64>>()
                .ok(),
            _ => None,
        }
    }

    fn region_windows(&self, slot: usize) -> Vec<(u32, u32)> {
        match self {
            Self::Vision(engine) => StepEngine::region_windows(&**engine, slot),
            _ => Vec::new(),
        }
    }

    fn region_read(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u16>, EngineError> {
        match self {
            Self::Vision(engine) => StepEngine::region_read(&**engine, slot, first, count),
            _ => Err(EngineError("this engine holds no image rows".into())),
        }
    }

    fn region_places(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u64>, EngineError> {
        match self {
            Self::Vision(engine) => StepEngine::region_places(&**engine, slot, first, count),
            _ => Err(EngineError("this engine holds no image rows".into())),
        }
    }

    fn region_memory(&self) -> Option<Arc<DeviceBuffer>> {
        match self {
            Self::Vision(engine) => StepEngine::region_memory(&**engine),
            _ => None,
        }
    }

    fn placed_rows_card(&self) -> Option<u32> {
        match self {
            Self::Nano(engine) => StepEngine::placed_rows_card(&**engine),
            _ => None,
        }
    }

    fn place_image_rows(&mut self, rows: Vec<PlacedRow>) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::place_image_rows(&mut **engine, rows),
            _ => Err(EngineError(
                "this engine reads no image rows in place".into(),
            )),
        }
    }

    fn leave_placed_rows(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::leave_placed_rows(&mut **engine),
            _ => Ok(()),
        }
    }

    fn prepare_images(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::prepare_images(&mut **engine),
            Self::Nano(engine) => StepEngine::prepare_images(&mut **engine),
            Self::Group(group) => group.engine.prepare_images(),
            _ => Err(EngineError(
                "image rows are not built for this engine".into(),
            )),
        }
    }

    fn set_pass_images(&mut self, pass: Option<PassImages>) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::set_pass_images(&mut **engine, pass),
            Self::Group(group) => group.engine.set_pass_images(pass),
            _ => match pass {
                None => Ok(()),
                Some(_) => Err(EngineError(
                    "image rows are not built for this engine".into(),
                )),
            },
        }
    }

    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Dense(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Encoder(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::PostNorm(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Whisper(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::VoxCpm2(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Nano(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Stream(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::StreamSpan(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::StreamGroup(engine) => StepEngine::set_table_row(&mut engine.engine, slot, row),
            Self::Vision(engine) => StepEngine::set_table_row(&mut **engine, slot, row),
            Self::Group(group) => group.engine.set_table_row(slot, row),
            Self::DenseGroup(group) => group.engine.set_table_row(slot, row),
        }
    }

    fn write_lane_origin(&mut self, region: usize, origin: u32) -> Result<(), EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::write_lane_origin(&mut **engine, region, origin),
            Self::DenseGroup(group) => group.engine.write_lane_origin(region, origin),
            _ => crate::plugin::serving::one_lane_origin(origin),
        }
    }

    fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        match self {
            Self::Dense(engine) => StepEngine::kv_lanes(&**engine),
            Self::DenseGroup(group) => group.engine.kv_lanes(),
            _ => None,
        }
    }

    fn table_block_positions(&self) -> usize {
        match self {
            Self::DenseGroup(group) => group.engine.table_block_positions(),
            Self::Nano(engine) => StepEngine::table_block_positions(&**engine),
            _ => crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
        }
    }

    fn host_blocks(&self) -> usize {
        match self {
            Self::Nano(engine) => StepEngine::host_blocks(&**engine),
            _ => 1,
        }
    }

    fn pool_account_count(&self) -> usize {
        match self {
            Self::Nano(engine) => StepEngine::pool_account_count(&**engine),
            _ => 1,
        }
    }

    // the pass scratch is one card's dense engine's and the Stream engine's (its chunk run's wide passes): a group's
    // ranks keep their scratch whole
    fn pass_scratch_words(&self, words: &[usize]) -> Option<tenta_pool_runtime::PassScratchWords> {
        match self {
            Self::Dense(engine) => StepEngine::pass_scratch_words(&**engine, words),
            Self::Stream(engine) => StepEngine::pass_scratch_words(&**engine, words),
            Self::StreamSpan(engine) => StepEngine::pass_scratch_words(&**engine, words),
            Self::StreamGroup(engine) => StepEngine::pass_scratch_words(&engine.engine, words),
            _ => None,
        }
    }

    fn wide_pass_rows(&self) -> Option<usize> {
        match self {
            Self::Nano(engine) => StepEngine::wide_pass_rows(&**engine),
            Self::Stream(engine) => StepEngine::wide_pass_rows(&**engine),
            Self::StreamSpan(engine) => StepEngine::wide_pass_rows(&**engine),
            Self::StreamGroup(engine) => StepEngine::wide_pass_rows(&engine.engine),
            // named one by one: an engine whose answer is left out here runs a chunk run a chunk at a time, unnoticed
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => None,
        }
    }

    fn step_wide(
        &mut self,
        rows: &[StepRow],
        pieces: &[usize],
        headless: bool,
    ) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::step_wide(&mut **engine, rows, pieces, headless),
            Self::Stream(engine) => StepEngine::step_wide(&mut **engine, rows, pieces, headless),
            Self::StreamSpan(engine) => {
                StepEngine::step_wide(&mut **engine, rows, pieces, headless)
            }
            Self::StreamGroup(engine) => {
                StepEngine::step_wide(&mut engine.engine, rows, pieces, headless)
            }
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => {
                Err(EngineError("this engine runs no wide prompt pass".into()))
            }
        }
    }

    fn runs_wide_runs(&self) -> bool {
        match self {
            Self::Nano(engine) => StepEngine::runs_wide_runs(&**engine),
            Self::StreamSpan(span) => StepEngine::runs_wide_runs(&**span),
            Self::StreamGroup(span) => StepEngine::runs_wide_runs(&span.engine),
            Self::Stream(_)
            | Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => false,
        }
    }

    fn step_wide_run(&mut self, passes: &[crate::plugin::WidePass<'_>]) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::step_wide_run(&mut **engine, passes),
            Self::StreamSpan(span) => StepEngine::step_wide_run(&mut **span, passes),
            Self::StreamGroup(span) => span.told(|group| StepEngine::step_wide_run(group, passes)),
            Self::Stream(_)
            | Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => {
                for pass in passes {
                    StepEngine::step_wide(self, pass.rows, pass.pieces, pass.headless)?;
                }
                Ok(())
            }
        }
    }

    fn walks_a_cut(&self, seat: usize) -> bool {
        match self {
            Self::Stream(engine) => StepEngine::walks_a_cut(&**engine, seat),
            Self::StreamSpan(engine) => StepEngine::walks_a_cut(&**engine, seat),
            Self::StreamGroup(engine) => StepEngine::walks_a_cut(&engine.engine, seat),
            Self::Dense(engine) => StepEngine::walks_a_cut(&**engine, seat),
            Self::DenseGroup(group) => group.engine.walks_a_cut(seat),
            _ => false,
        }
    }

    /// The `Stream` engine, and the dense engine's Gemma 4 program on one card or on a dense tensor group (ABI 80).
    fn cuts_prompt_passes(&self, ring_lanes: bool) -> bool {
        match self {
            Self::Stream(engine) => StepEngine::cuts_prompt_passes(&**engine, ring_lanes),
            Self::StreamSpan(engine) => StepEngine::cuts_prompt_passes(&**engine, ring_lanes),
            Self::StreamGroup(engine) => StepEngine::cuts_prompt_passes(&engine.engine, ring_lanes),
            Self::Dense(engine) => StepEngine::cuts_prompt_passes(&**engine, ring_lanes),
            Self::DenseGroup(group) => group.engine.cuts_prompt_passes(),
            _ => false,
        }
    }

    fn cut_pass_rows(&self, seat: usize) -> Option<usize> {
        match self {
            Self::Stream(engine) => StepEngine::cut_pass_rows(&**engine, seat),
            _ => None,
        }
    }

    fn step_prompt_cut(
        &mut self,
        rows: &[StepRow],
        pass_rows: usize,
        headless: bool,
        budget: std::time::Duration,
    ) -> Result<bool, EngineError> {
        match self {
            Self::Stream(engine) => {
                StepEngine::step_prompt_cut(&mut **engine, rows, pass_rows, headless, budget)
            }
            Self::StreamSpan(engine) => {
                StepEngine::step_prompt_cut(&mut **engine, rows, pass_rows, headless, budget)
            }
            Self::StreamGroup(engine) => {
                StepEngine::step_prompt_cut(&mut engine.engine, rows, pass_rows, headless, budget)
            }
            Self::Dense(engine) => {
                StepEngine::step_prompt_cut(&mut **engine, rows, pass_rows, headless, budget)
            }
            // a chunk wider than a pass is never cut: it runs its passes whole as the uncut road does
            Self::DenseGroup(group) if rows.len() <= pass_rows => group
                .told(|engine| engine.step_prompt_cut(rows, rows.len(), headless, Some(budget)))
                .map(|whole| !whole),
            Self::DenseGroup(_) => {
                let passes = rows.len().div_ceil(pass_rows.max(1));
                for (at, pass) in rows.chunks(pass_rows.max(1)).enumerate() {
                    StepEngine::step_prompt(self, pass, pass.len(), headless || at + 1 < passes)?;
                }
                Ok(false)
            }
            _ => Err(EngineError("this engine cuts no prompt pass".into())),
        }
    }

    fn pass_scratch_rows(&self) -> Option<usize> {
        match self {
            Self::Dense(engine) => StepEngine::pass_scratch_rows(&**engine),
            _ => None,
        }
    }

    fn stored_lane_hold(&self) -> Option<(u64, usize, usize)> {
        match self {
            Self::Stream(engine) => StepEngine::stored_lane_hold(&**engine),
            Self::StreamSpan(engine) => StepEngine::stored_lane_hold(&**engine),
            Self::StreamGroup(engine) => StepEngine::stored_lane_hold(&engine.engine),
            _ => None,
        }
    }

    fn hold_store_lanes(
        &mut self,
        slots: usize,
        quiet: bool,
        extent: usize,
        next_id: &mut dyn FnMut() -> u64,
    ) -> Result<u64, EngineError> {
        match self {
            Self::Stream(engine) => {
                StepEngine::hold_store_lanes(&mut **engine, slots, quiet, extent, next_id)
            }
            Self::StreamSpan(engine) => {
                StepEngine::hold_store_lanes(&mut **engine, slots, quiet, extent, next_id)
            }
            Self::StreamGroup(engine) => {
                StepEngine::hold_store_lanes(&mut engine.engine, slots, quiet, extent, next_id)
            }
            _ => Ok(0),
        }
    }

    fn drop_store_lanes(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Stream(engine) => StepEngine::drop_store_lanes(&mut **engine),
            Self::StreamSpan(engine) => StepEngine::drop_store_lanes(&mut **engine),
            Self::StreamGroup(engine) => StepEngine::drop_store_lanes(&mut engine.engine),
            _ => Ok(()),
        }
    }

    fn pass_scratch_mapped(&self) -> u64 {
        match self {
            Self::Dense(engine) => StepEngine::pass_scratch_mapped(&**engine),
            Self::Stream(engine) => StepEngine::pass_scratch_mapped(&**engine),
            Self::StreamSpan(engine) => StepEngine::pass_scratch_mapped(&**engine),
            Self::StreamGroup(engine) => StepEngine::pass_scratch_mapped(&engine.engine),
            _ => 0,
        }
    }

    fn map_pass_scratch(&mut self, rows: usize) -> Result<bool, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::map_pass_scratch(&mut **engine, rows),
            Self::Stream(engine) => StepEngine::map_pass_scratch(&mut **engine, rows),
            Self::StreamSpan(engine) => StepEngine::map_pass_scratch(&mut **engine, rows),
            Self::StreamGroup(engine) => StepEngine::map_pass_scratch(&mut engine.engine, rows),
            _ => Ok(true),
        }
    }

    fn zero_pass_scratch(&self) -> Result<(), EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::zero_pass_scratch(&**engine),
            Self::Stream(engine) => StepEngine::zero_pass_scratch(&**engine),
            Self::StreamSpan(engine) => StepEngine::zero_pass_scratch(&**engine),
            Self::StreamGroup(engine) => StepEngine::zero_pass_scratch(&engine.engine),
            _ => Ok(()),
        }
    }

    fn unmap_pass_scratch(&mut self) -> Result<u64, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::unmap_pass_scratch(&mut **engine),
            Self::Stream(engine) => StepEngine::unmap_pass_scratch(&mut **engine),
            Self::StreamSpan(engine) => StepEngine::unmap_pass_scratch(&mut **engine),
            Self::StreamGroup(engine) => StepEngine::unmap_pass_scratch(&mut engine.engine),
            _ => Ok(0),
        }
    }

    fn staging_windows_bytes(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> u64 {
        match self {
            Self::Dense(engine) => StepEngine::staging_windows_bytes(&**engine, reach, cut),
            Self::Stream(engine) => StepEngine::staging_windows_bytes(&**engine, reach, cut),
            Self::StreamSpan(engine) => StepEngine::staging_windows_bytes(&**engine, reach, cut),
            Self::StreamGroup(engine) => {
                StepEngine::staging_windows_bytes(&engine.engine, reach, cut)
            }
            _ => 0,
        }
    }

    fn staging_windows_reach(&self, promised: usize, through: usize) -> usize {
        match self {
            Self::Dense(engine) => StepEngine::staging_windows_reach(&**engine, promised, through),
            Self::Stream(engine) => StepEngine::staging_windows_reach(&**engine, promised, through),
            Self::StreamSpan(engine) => {
                StepEngine::staging_windows_reach(&**engine, promised, through)
            }
            Self::StreamGroup(engine) => {
                StepEngine::staging_windows_reach(&engine.engine, promised, through)
            }
            _ => promised,
        }
    }

    fn staging_windows_hold(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> bool {
        match self {
            Self::Dense(engine) => StepEngine::staging_windows_hold(&**engine, reach, cut),
            Self::Stream(engine) => StepEngine::staging_windows_hold(&**engine, reach, cut),
            Self::StreamSpan(engine) => StepEngine::staging_windows_hold(&**engine, reach, cut),
            Self::StreamGroup(engine) => {
                StepEngine::staging_windows_hold(&engine.engine, reach, cut)
            }
            _ => true,
        }
    }

    fn staging_windows_mapped(&self) -> u64 {
        match self {
            Self::Dense(engine) => StepEngine::staging_windows_mapped(&**engine),
            Self::Stream(engine) => StepEngine::staging_windows_mapped(&**engine),
            Self::StreamSpan(engine) => StepEngine::staging_windows_mapped(&**engine),
            Self::StreamGroup(engine) => StepEngine::staging_windows_mapped(&engine.engine),
            _ => 0,
        }
    }

    fn map_staging_windows(
        &mut self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> Result<bool, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::map_staging_windows(&mut **engine, reach, cut),
            Self::Stream(engine) => StepEngine::map_staging_windows(&mut **engine, reach, cut),
            Self::StreamSpan(engine) => StepEngine::map_staging_windows(&mut **engine, reach, cut),
            Self::StreamGroup(engine) => {
                StepEngine::map_staging_windows(&mut engine.engine, reach, cut)
            }
            _ => Ok(false),
        }
    }

    fn unmap_staging_windows(&mut self) -> Result<u64, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::unmap_staging_windows(&mut **engine),
            Self::Stream(engine) => StepEngine::unmap_staging_windows(&mut **engine),
            Self::StreamSpan(engine) => StepEngine::unmap_staging_windows(&mut **engine),
            Self::StreamGroup(engine) => StepEngine::unmap_staging_windows(&mut engine.engine),
            _ => Ok(0),
        }
    }

    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Dense(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Encoder(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::PostNorm(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Whisper(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::VoxCpm2(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Nano(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Stream(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::StreamSpan(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::StreamGroup(engine) => StepEngine::reset_slot(&engine.engine, slot),
            Self::Vision(engine) => StepEngine::reset_slot(&**engine, slot),
            Self::Group(group) => group.engine.reset_slot(slot),
            Self::DenseGroup(group) => group.engine.reset_slot(slot),
        }
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Dense(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Encoder(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::PostNorm(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Whisper(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::VoxCpm2(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Nano(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Stream(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::StreamSpan(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::StreamGroup(engine) => {
                engine.told(|group| StepEngine::step(group, rows, per_seat))
            }
            Self::Vision(engine) => StepEngine::step(&mut **engine, rows, per_seat),
            Self::Group(group) => group.told(|engine| engine.step(rows, per_seat)),
            Self::DenseGroup(group) => group.told(|engine| engine.step(rows, per_seat)),
        }
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::step_prompt(&mut **engine, rows, per_seat, headless),
            Self::Card(engine) => StepEngine::step_prompt(&mut **engine, rows, per_seat, headless),
            Self::Stream(engine) => {
                StepEngine::step_prompt(&mut **engine, rows, per_seat, headless)
            }
            Self::StreamSpan(engine) => {
                StepEngine::step_prompt(&mut **engine, rows, per_seat, headless)
            }
            Self::Nano(engine) => StepEngine::step_prompt(&mut **engine, rows, per_seat, headless),
            Self::StreamGroup(engine) => {
                StepEngine::step_prompt(&mut engine.engine, rows, per_seat, headless)
            }
            Self::Group(group) => group.told(|engine| engine.step_prompt(rows, per_seat, headless)),
            Self::DenseGroup(group) => {
                group.told(|engine| engine.step_prompt(rows, per_seat, headless))
            }
            _ if headless => StepEngine::step_headless(self, rows, per_seat),
            _ => StepEngine::step(self, rows, per_seat),
        }
    }

    fn mixed_pass(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::mixed_pass(&**engine),
            Self::Group(group) => group.engine.mixed_pass(),
            // the dense Gemma 4 program on one card (a group of it runs no mixed pass)
            Self::Dense(engine) => StepEngine::mixed_pass(&**engine),
            _ => false,
        }
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::admit_group_origin(&**engine, firsts),
            Self::Stream(engine) => StepEngine::admit_group_origin(&**engine, firsts),
            Self::StreamSpan(engine) => StepEngine::admit_group_origin(&**engine, firsts),
            Self::StreamGroup(engine) => StepEngine::admit_group_origin(&engine.engine, firsts),
            Self::Group(group) => group.engine.admit_group_origin(firsts),
            _ => Ok(()),
        }
    }

    fn step_runs(
        &mut self,
        runs: &[crate::engine::MixedRun<'_>],
        head_rows: &[u32],
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_runs(&mut **engine, runs, head_rows),
            Self::Group(group) => group.told(|engine| engine.step_runs(runs, head_rows)),
            Self::Dense(engine) => StepEngine::step_runs(&mut **engine, runs, head_rows),
            _ => Err("this engine runs no mixed pass".into()),
        }
    }

    fn has_room_for(&self, first: usize, rows: usize) -> bool {
        match self {
            Self::Nano(engine) => engine.has_room_for(first, rows),
            _ => true,
        }
    }

    fn packs_prompts(&self, rows: usize, cut: bool) -> bool {
        match self {
            Self::Nano(engine) => engine.packs_prompts(rows, cut),
            Self::Card(engine) => engine.packs_prompts(rows, cut),
            _ => false,
        }
    }

    fn resumes_prompts(&self, runs: &[crate::engine::MixedRun<'_>], deciding: &[usize]) -> bool {
        match self {
            Self::Nano(engine) => engine.resumes_prompts(runs, deciding),
            Self::Card(engine) => engine.resumes_prompts(runs, deciding),
            _ => false,
        }
    }

    fn step_prompts(
        &mut self,
        runs: &[crate::engine::MixedRun<'_>],
        deciding: &[usize],
        budget: Option<std::time::Duration>,
    ) -> Result<crate::engine::PromptReturn, EngineError> {
        match self {
            Self::Nano(engine) => engine.step_prompts(runs, deciding, budget),
            Self::Card(engine) => engine
                .step_prompts(runs, deciding, budget)
                .map(crate::engine::PromptReturn::of),
            _ => Err("this engine packs no prompt chunks".into()),
        }
    }

    fn drop_prompt_cut(&mut self, slot: usize) {
        match self {
            Self::Dense(engine) => engine.drop_prompt_cut(slot),
            Self::DenseGroup(group) => group.engine.drop_prompt_cut(slot),
            Self::Nano(engine) => engine.drop_prompt_cut(slot),
            Self::Card(engine) => engine.drop_prompt_cut_of(slot),
            _ => {}
        }
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Dense(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Encoder(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::PostNorm(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Whisper(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::VoxCpm2(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Nano(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Stream(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::StreamSpan(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::StreamGroup(engine) => {
                engine.told(|group| StepEngine::step_headless(group, rows, per_seat))
            }
            Self::Vision(engine) => StepEngine::step_headless(&mut **engine, rows, per_seat),
            Self::Group(group) => group.told(|engine| engine.step_headless(rows, per_seat)),
            Self::DenseGroup(group) => {
                group.told(|engine| engine.step_prompt(rows, per_seat, true))
            }
        }
    }

    fn encodes_first_position(&self) -> bool {
        matches!(self, Self::PostNorm(_))
    }

    fn admit_encode(&self, inputs: &[(&[u32], u32, &[u32])]) -> Result<(), EngineError> {
        match self {
            Self::PostNorm(engine) => engine.admit_word(inputs),
            Self::Encoder(engine) => StepEngine::admit_encode(&**engine, inputs),
            _ => Ok(()),
        }
    }

    fn bound_encode_by_pool(&mut self, bytes: u64) {
        if let Self::Encoder(engine) = self {
            engine.bound_by_pool(bytes);
        }
    }

    fn encode_window(&self) -> usize {
        match self {
            Self::Encoder(engine) => StepEngine::encode_window(&**engine),
            Self::PostNorm(engine) => StepEngine::encode_window(&**engine),
            Self::Whisper(engine) => StepEngine::encode_window(&**engine),
            Self::Stream(engine) => StepEngine::encode_window(&**engine),
            Self::StreamSpan(engine) => StepEngine::encode_window(&**engine),
            Self::StreamGroup(engine) => StepEngine::encode_window(&engine.engine),
            Self::Vision(engine) => StepEngine::encode_window(&**engine),
            _ => 0,
        }
    }

    fn encode(
        &mut self,
        tokens: &[u32],
        output: u32,
        select: &[u32],
    ) -> Result<Vec<f32>, EngineError> {
        match self {
            Self::Encoder(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            Self::PostNorm(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            Self::Whisper(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            Self::Stream(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            Self::StreamSpan(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            Self::StreamGroup(engine) => {
                StepEngine::encode(&mut engine.engine, tokens, output, select)
            }
            Self::Vision(engine) => StepEngine::encode(&mut **engine, tokens, output, select),
            _ => Err(EngineError("encode is not built for this engine".into())),
        }
    }

    fn encode_many(
        &mut self,
        inputs: &[(&[u32], u32, &[u32])],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        match self {
            Self::Encoder(engine) => StepEngine::encode_many(&mut **engine, inputs),
            Self::PostNorm(engine) => StepEngine::encode_many(&mut **engine, inputs),
            Self::Whisper(engine) => StepEngine::encode_many(&mut **engine, inputs),
            Self::Stream(engine) => StepEngine::encode_many(&mut **engine, inputs),
            Self::StreamSpan(engine) => StepEngine::encode_many(&mut **engine, inputs),
            Self::StreamGroup(engine) => StepEngine::encode_many(&mut engine.engine, inputs),
            Self::Vision(engine) => StepEngine::encode_many(&mut **engine, inputs),
            _ => Err(EngineError("encode is not built for this engine".into())),
        }
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::logits(&**engine, row),
            Self::Dense(engine) => StepEngine::logits(&**engine, row),
            Self::Encoder(engine) => StepEngine::logits(&**engine, row),
            Self::PostNorm(engine) => StepEngine::logits(&**engine, row),
            Self::Whisper(engine) => StepEngine::logits(&**engine, row),
            Self::VoxCpm2(engine) => StepEngine::logits(&**engine, row),
            Self::Nano(engine) => StepEngine::logits(&**engine, row),
            Self::Stream(engine) => StepEngine::logits(&**engine, row),
            Self::StreamSpan(engine) => StepEngine::logits(&**engine, row),
            Self::StreamGroup(engine) => StepEngine::logits(&engine.engine, row),
            Self::Vision(engine) => StepEngine::logits(&**engine, row),
            Self::Group(group) => group.engine.logits(row),
            Self::DenseGroup(group) => group.engine.logits(row),
        }
    }

    fn step_picks(&mut self, rows: &[StepRow]) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::Dense(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::Whisper(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::VoxCpm2(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::Nano(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::Stream(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::StreamSpan(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::StreamGroup(engine) => StepEngine::step_picks(&mut engine.engine, rows),
            Self::Vision(engine) => StepEngine::step_picks(&mut **engine, rows),
            Self::Group(group) => group.told(|engine| engine.step_picks(rows)).map(Some),
            Self::DenseGroup(group) => group.told(|engine| engine.step_picks(rows)).map(Some),
            _ => {
                StepEngine::step(self, rows, 1)?;
                Ok(None)
            }
        }
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::Dense(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::Whisper(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::VoxCpm2(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::Nano(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::Stream(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::StreamSpan(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::StreamGroup(engine) => StepEngine::greedy_picks(&mut engine.engine, rows),
            Self::Vision(engine) => StepEngine::greedy_picks(&mut **engine, rows),
            Self::Group(group) => group.engine.greedy_picks(rows).map(Some),
            Self::DenseGroup(group) => group.engine.greedy_picks(rows).map(Some),
            _ => Ok(None),
        }
    }

    // Every engine is named: a rest that is not named (`_`) sent Nano's draws to the host from 2026-12-23 to 27.
    #[deny(clippy::wildcard_enum_match_arm)]
    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::sampled_picks(&mut **engine, picks),
            Self::Dense(engine) => StepEngine::sampled_picks(&mut **engine, picks),
            Self::Stream(engine) => StepEngine::sampled_picks(&mut **engine, picks),
            Self::StreamSpan(engine) => StepEngine::sampled_picks(&mut **engine, picks),
            Self::StreamGroup(engine) => StepEngine::sampled_picks(&mut engine.engine, picks),
            Self::Group(group) => group.told(|engine| engine.sampled_picks(picks)),
            Self::DenseGroup(group) => group.engine.sampled_picks(picks).map(Some),
            Self::Nano(engine) => StepEngine::sampled_picks(&mut **engine, picks),
            Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Vision(_) => Ok(None),
        }
    }

    #[deny(clippy::wildcard_enum_match_arm)]
    fn speculative_picks(
        &mut self,
        picks: &[crate::sampled_picker::JudgedRow],
    ) -> Result<Option<Vec<tenta_device::plugin::repr::SpeculativePickRepr>>, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::speculative_picks(&mut **engine, picks),
            Self::DenseGroup(group) => group.engine.speculative_picks(picks),
            Self::Nano(engine) => StepEngine::speculative_picks(&mut **engine, picks),
            Self::Card(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::StreamGroup(_)
            | Self::Vision(_)
            | Self::Group(_) => Ok(None),
        }
    }

    fn draft_under(
        &mut self,
        seat: usize,
        draw: Option<(usize, tenta_device::plugin::repr::SamplingParamsRepr)>,
    ) {
        match self {
            Self::Dense(engine) => engine.layered_draft_under(seat, draw),
            Self::DenseGroup(group) => group.engine.layered_draft_under(seat, draw),
            _ => {}
        }
    }

    fn drawn_drafts(
        &self,
        walk: (usize, usize, u32),
        tokens: &[u32],
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> usize {
        match self {
            Self::Dense(engine) => engine.layered_drawn(walk, tokens, out),
            Self::DenseGroup(group) => group.engine.layered_drawn(walk, tokens, out),
            _ => tenta_pool_runtime::selector::DrawnDrafts::default().answer(walk, tokens, out),
        }
    }

    fn logits_rows_into(
        &mut self,
        wanted: &[usize],
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::Group(group) => group.engine.logits_rows_into(wanted, into),
            Self::DenseGroup(group) => group.engine.logits_rows_into(wanted, into),
            Self::Dense(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::Encoder(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::PostNorm(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::Whisper(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::VoxCpm2(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::Nano(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::Stream(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::StreamSpan(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
            Self::StreamGroup(engine) => {
                StepEngine::logits_rows_into(&mut engine.engine, wanted, into)
            }
            Self::Vision(engine) => StepEngine::logits_rows_into(&mut **engine, wanted, into),
        }
    }

    fn defers_steps(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::defers_steps(&**engine),
            Self::Dense(engine) => StepEngine::defers_steps(&**engine),
            Self::DenseGroup(group) => group.engine.defers_steps(),
            _ => false,
        }
    }

    fn step_submit(
        &mut self,
        rows: &[StepRow],
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_submit(&mut **engine, rows),
            Self::Dense(engine) => StepEngine::step_submit(&mut **engine, rows),
            Self::DenseGroup(group) => group.told(|engine| engine.step_submit(rows)),
            _ => Err(EngineError("this engine steps synchronously".into())),
        }
    }

    fn chain_supported(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::chain_supported(&**engine),
            Self::Dense(engine) => StepEngine::chain_supported(&**engine),
            Self::DenseGroup(group) => group.engine.chain_supported(),
            Self::Stream(engine) => StepEngine::chain_supported(&**engine),
            Self::StreamSpan(engine) => StepEngine::chain_supported(&**engine),
            Self::StreamGroup(engine) => StepEngine::chain_supported(&engine.engine),
            Self::Nano(engine) => StepEngine::chain_supported(&**engine),
            _ => false,
        }
    }

    fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        match self {
            Self::Card(engine) => StepEngine::chain_would_drain(&**engine, rows),
            Self::Dense(engine) => StepEngine::chain_would_drain(&**engine, rows),
            Self::DenseGroup(group) => group.engine.chain_would_drain(rows),
            Self::Stream(engine) => StepEngine::chain_would_drain(&**engine, rows),
            Self::StreamSpan(engine) => StepEngine::chain_would_drain(&**engine, rows),
            Self::StreamGroup(engine) => StepEngine::chain_would_drain(&engine.engine, rows),
            Self::Nano(engine) => StepEngine::chain_would_drain(&**engine, rows),
            _ => true,
        }
    }

    /// A span's and a group's drawn rounds are asked for unchained.
    fn draws_chained(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::draws_chained(&**engine),
            Self::Dense(engine) => StepEngine::draws_chained(&**engine),
            Self::Stream(engine) => StepEngine::draws_chained(&**engine),
            Self::Nano(engine) => StepEngine::draws_chained(&**engine),
            _ => false,
        }
    }

    fn submit_picks(
        &mut self,
        rows: &[StepRow],
        chain: Option<crate::engine::ChainPlan>,
        draws: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        slot: usize,
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::submit_picks(&mut **engine, rows, chain, draws, slot),
            Self::Dense(engine) => {
                StepEngine::submit_picks(&mut **engine, rows, chain, draws, slot)
            }
            Self::DenseGroup(group) => group.told(|engine| {
                engine.submit_greedy(
                    rows,
                    chain.map(|plan| (plan.previous_slot, plan.sources)),
                    slot,
                )
            }),
            Self::Stream(engine) => {
                StepEngine::submit_picks(&mut **engine, rows, chain, draws, slot)
            }
            Self::StreamSpan(engine) => {
                StepEngine::submit_picks(&mut **engine, rows, chain, draws, slot)
            }
            Self::StreamGroup(engine) => {
                StepEngine::submit_picks(&mut engine.engine, rows, chain, draws, slot)
            }
            Self::Nano(engine) => StepEngine::submit_picks(&mut **engine, rows, chain, draws, slot),
            _ => Err(EngineError("this engine cannot chain steps".into())),
        }
    }

    fn collect_picks(
        &self,
        flight: &crate::engine::CardStepFlight,
        slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::collect_picks(&**engine, flight, slot),
            Self::Dense(engine) => StepEngine::collect_picks(&**engine, flight, slot),
            Self::DenseGroup(group) => group.engine.collect_greedy(flight, slot),
            Self::Stream(engine) => StepEngine::collect_picks(&**engine, flight, slot),
            Self::StreamSpan(engine) => StepEngine::collect_picks(&**engine, flight, slot),
            Self::Nano(engine) => StepEngine::collect_picks(&**engine, flight, slot),
            Self::StreamGroup(engine) => StepEngine::collect_picks(&engine.engine, flight, slot),
            _ => Err(EngineError("this engine cannot chain steps".into())),
        }
    }

    fn step_done(&self, flight: &crate::engine::CardStepFlight) -> Result<bool, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_done(&**engine, flight),
            Self::Dense(engine) => StepEngine::step_done(&**engine, flight),
            Self::DenseGroup(group) => group.engine.step_done(flight),
            Self::Stream(engine) => StepEngine::step_done(&**engine, flight),
            Self::StreamSpan(engine) => StepEngine::step_done(&**engine, flight),
            Self::Nano(engine) => StepEngine::step_done(&**engine, flight),
            Self::StreamGroup(engine) => StepEngine::step_done(&engine.engine, flight),
            _ => Err(EngineError("this engine steps synchronously".into())),
        }
    }

    fn reads_side_rows(&self) -> bool {
        matches!(
            self,
            Self::Stream(_) | Self::StreamSpan(_) | Self::StreamGroup(_)
        )
    }

    fn chains_behind(&self, rows: &[StepRow]) -> bool {
        match self {
            Self::Stream(engine) => StepEngine::chains_behind(&**engine, rows),
            Self::StreamSpan(engine) => StepEngine::chains_behind(&**engine, rows),
            Self::StreamGroup(engine) => StepEngine::chains_behind(&engine.engine, rows),
            _ => false,
        }
    }

    fn release_rows_behind(&mut self) {
        if let Self::Stream(engine) = self {
            StepEngine::release_rows_behind(&mut **engine);
        }
    }

    fn stage_side_rows_behind(
        &mut self,
        keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
        rows: Option<&tenta_device::plugin::repr::StepSideRows>,
    ) -> Result<(), EngineError> {
        match self {
            Self::Stream(engine) => StepEngine::stage_side_rows_behind(&mut **engine, keys, rows),
            Self::StreamSpan(engine) => {
                StepEngine::stage_side_rows_behind(&mut **engine, keys, rows)
            }
            Self::StreamGroup(engine) => {
                StepEngine::stage_side_rows_behind(&mut engine.engine, keys, rows)
            }
            _ => Err(EngineError(
                "this engine stages no side rows behind a round".into(),
            )),
        }
    }

    fn step_collect(
        &mut self,
        flight: &crate::engine::CardStepFlight,
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::step_collect(&mut **engine, flight, into),
            Self::Dense(engine) => StepEngine::step_collect(&mut **engine, flight, into),
            Self::DenseGroup(group) => group.told(|engine| {
                engine.step_collect(flight, into, crate::engine::LOGITS_COPY_THREADS)
            }),
            _ => Err(EngineError("this engine steps synchronously".into())),
        }
    }

    fn logits_into(&mut self, into: &mut [&mut [f32]]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Dense(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Encoder(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::PostNorm(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Whisper(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::VoxCpm2(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Nano(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Stream(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::StreamSpan(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::StreamGroup(engine) => StepEngine::logits_into(&mut engine.engine, into),
            Self::Vision(engine) => StepEngine::logits_into(&mut **engine, into),
            Self::Group(group) => group.engine.logits_into(into),
            Self::DenseGroup(group) => group.engine.logits_into(into),
        }
    }

    fn record_decode_graphs(&mut self, rows: usize) -> Result<usize, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::Dense(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::Encoder(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::PostNorm(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::Whisper(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::VoxCpm2(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::Nano(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::Stream(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::StreamSpan(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            Self::StreamGroup(engine) => StepEngine::record_decode_graphs(&mut engine.engine, rows),
            Self::Vision(engine) => StepEngine::record_decode_graphs(&mut **engine, rows),
            // a rank records its own counts (`engine::group_warm_counts`), which reach past a card's
            Self::Group(group) => group.engine.record_decode_graphs(usize::MAX),
            // a dense rank records a decode graph at its first step of a row count
            Self::DenseGroup(_) => Ok(0),
        }
    }

    fn kv_image_bytes(&self, blocks: usize) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::Dense(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::Encoder(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::PostNorm(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::Whisper(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::VoxCpm2(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::Nano(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::Stream(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::StreamSpan(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            Self::StreamGroup(engine) => StepEngine::kv_image_bytes(&engine.engine, blocks),
            Self::Vision(engine) => StepEngine::kv_image_bytes(&**engine, blocks),
            // a group keeps its cache in pieces on its cards and exports none of it
            Self::Group(_) | Self::DenseGroup(_) => 0,
        }
    }

    fn kv_block_bytes(&self) -> (u64, u64) {
        match self {
            Self::Card(engine) => StepEngine::kv_block_bytes(&**engine),
            Self::Dense(engine) => StepEngine::kv_block_bytes(&**engine),
            Self::Stream(engine) => StepEngine::kv_block_bytes(&**engine),
            Self::Nano(engine) => StepEngine::kv_block_bytes(&**engine),
            // the encoders, the speech decoder and the tower export no blocks; a group exports none of its pieces
            _ => (0, 0),
        }
    }

    fn cached_layers(&self) -> usize {
        match self {
            Self::Card(engine) => StepEngine::cached_layers(&**engine),
            Self::Dense(engine) => StepEngine::cached_layers(&**engine),
            Self::Stream(engine) => StepEngine::cached_layers(&**engine),
            _ => 0,
        }
    }

    fn export_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Dense(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Encoder(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::PostNorm(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Whisper(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::VoxCpm2(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Nano(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Stream(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::StreamSpan(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::StreamGroup(engine) => {
                StepEngine::export_blocks(&engine.engine, blocks, start, window)
            }
            Self::Vision(engine) => StepEngine::export_blocks(&**engine, blocks, start, window),
            Self::Group(_) | Self::DenseGroup(_) => Err(EngineError(
                "a tensor group does not export its key/value blocks".into(),
            )),
        }
    }

    fn streaming_ring_bytes_for(
        &self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        match self {
            Self::Card(engine) => {
                engine.streaming_ring_bytes_for(streamed_blocks, part_rows, longest)
            }
            Self::Dense(engine) => {
                StepEngine::streaming_ring_bytes_for(&**engine, streamed_blocks, part_rows, longest)
            }
            _ => 0,
        }
    }

    fn rings_carry(&self, longest: usize) -> bool {
        match self {
            Self::Card(engine) => engine.rings_carry(longest),
            Self::Dense(engine) => StepEngine::rings_carry(&**engine, longest),
            _ => true,
        }
    }

    fn reads_its_store_in_place(&self) -> bool {
        match self {
            Self::Dense(engine) => StepEngine::reads_its_store_in_place(&**engine),
            Self::Stream(engine) => StepEngine::reads_its_store_in_place(&**engine),
            Self::StreamSpan(engine) => StepEngine::reads_its_store_in_place(&**engine),
            Self::StreamGroup(engine) => StepEngine::reads_its_store_in_place(&engine.engine),
            _ => false,
        }
    }

    fn streaming_part_rows_most(&self) -> u32 {
        match self {
            Self::Card(engine) => engine.streaming_part_rows_most(),
            Self::Dense(engine) => StepEngine::streaming_part_rows_most(&**engine),
            _ => 0,
        }
    }

    fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => engine.make_streaming_rings(streamed_blocks, part_rows, longest),
            Self::Dense(engine) => {
                StepEngine::make_streaming_rings(&mut **engine, streamed_blocks, part_rows, longest)
            }
            _ => Ok(()),
        }
    }

    fn drop_streaming_rings(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => engine.drop_streaming_rings(),
            Self::Dense(engine) => StepEngine::drop_streaming_rings(&mut **engine),
            _ => Ok(()),
        }
    }

    fn streamed_device_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => engine.streamed_device_bytes(),
            Self::Dense(engine) => StepEngine::streamed_device_bytes(&**engine),
            _ => 0,
        }
    }

    /// A tensor group's ranks' own road until the group map; one card's engine spills through the shared room road and
    /// refuses it by name ([`StepEngine::spills_on_its_device`]).
    fn spill_blocks(&mut self, moves: &[(u32, u32)]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::spill_blocks(&mut **engine, moves),
            Self::Group(group) => group.spill_blocks(moves),
            _ => Err(EngineError(
                "the host KV store streams the hybrid engine on one card and a tensor group".into(),
            )),
        }
    }

    fn spills_on_its_device(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::spills_on_its_device(&**engine),
            Self::Dense(engine) => StepEngine::spills_on_its_device(&**engine),
            Self::Stream(engine) => StepEngine::spills_on_its_device(&**engine),
            Self::StreamSpan(engine) => StepEngine::spills_on_its_device(&**engine),
            Self::StreamGroup(engine) => StepEngine::spills_on_its_device(&engine.engine),
            _ => false,
        }
    }

    fn open_disk_tier(
        &mut self,
        table: &mut tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
    ) -> Result<bool, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::open_disk_tier(&mut **engine, table, ask),
            _ => Ok(false),
        }
    }

    fn one_depth(&self) -> Result<Option<crate::engine::tier_store::OneDepth>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::one_depth(&**engine),
            Self::Dense(engine) => StepEngine::one_depth(&**engine),
            _ => Ok(None),
        }
    }

    fn open_store_as_the_tier(
        &mut self,
        table: &tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        ring_most: u32,
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => {
                StepEngine::open_store_as_the_tier(&mut **engine, table, ask, ring_most)
            }
            Self::Dense(engine) => {
                StepEngine::open_store_as_the_tier(&mut **engine, table, ask, ring_most)
            }
            _ => Err(EngineError(
                "only one card's engine, hybrid or dense, opens its store as the key/value disk tier".into(),
            )),
        }
    }

    fn stage_seat(&mut self, seat: Option<usize>) {
        match self {
            Self::Card(engine) => StepEngine::stage_seat(&mut **engine, seat),
            Self::Dense(engine) => StepEngine::stage_seat(&mut **engine, seat),
            _ => {}
        }
    }

    fn staged_pass_refusal(&self) -> Option<&'static str> {
        match self {
            Self::Dense(engine) => StepEngine::staged_pass_refusal(&**engine),
            _ => None,
        }
    }

    fn store_registered_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => engine.store_registered_bytes(),
            Self::Dense(engine) => StepEngine::store_registered_bytes(&**engine),
            Self::Stream(engine) => StepEngine::store_registered_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::store_registered_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::store_registered_bytes(&engine.engine),
            _ => 0,
        }
    }

    fn kv_e4m3(&self) -> bool {
        match self {
            Self::Dense(engine) => engine.kv_e4m3(),
            Self::Card(engine) => engine.kv_e4m3(),
            Self::Group(group) => group.kv_e4m3,
            Self::DenseGroup(group) => group.kv_e4m3,
            Self::Stream(engine) => engine.shape.kv_e4m3,
            Self::StreamSpan(span) => span.kv_e4m3(),
            Self::StreamGroup(group) => group.kv_e4m3,
            Self::Nano(engine) => StepEngine::kv_e4m3(&**engine),
            _ => false,
        }
    }

    fn seat_copies(&mut self) -> Option<&mut dyn crate::plugin::serving::park::SeatCopies> {
        match self {
            Self::Nano(engine) => StepEngine::seat_copies(&mut **engine),
            _ => None,
        }
    }

    fn snapshot_page_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Dense(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Encoder(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::PostNorm(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Whisper(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::VoxCpm2(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Nano(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Stream(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::snapshot_page_bytes(&engine.engine),
            Self::Vision(engine) => StepEngine::snapshot_page_bytes(&**engine),
            Self::Group(group) => group.engine.snapshot_page_bytes(),
            // a dense seat keeps nothing but its table row and its blocks
            Self::DenseGroup(_) => 0,
        }
    }

    fn snapshot_grid(&self) -> SnapshotGrid {
        match self {
            Self::Nano(engine) => StepEngine::snapshot_grid(&**engine),
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::StreamGroup(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => SnapshotGrid::PASSES,
        }
    }

    fn stands_on_page(&mut self, slot: usize, positions: usize) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::stands_on_page(&mut **engine, slot, positions),
            Self::Card(_)
            | Self::Dense(_)
            | Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::StreamGroup(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => Ok(()),
        }
    }

    fn snapshot_page_maker(&self) -> Result<Option<crate::driver::PinnedPageMaker>, EngineError> {
        match self {
            // this wrapper's page is the engine's state alone, a drafter attached or not (it carries no drafter
            // context, see `context_bytes`), so it is page-locked and copied without waiting either way
            Self::Card(engine) if engine.snapshot_page_bytes() != 0 => {
                let bytes = usize::try_from(engine.snapshot_page_bytes())
                    .map_err(|_| EngineError("page".into()))?;
                Ok(Some(engine.pinned_page_maker(bytes)))
            }
            Self::Card(_) => Ok(None),
            // a group carries no drafter context: its page is every rank's state, in rank order
            Self::Group(group) if group.engine.snapshot_page_bytes() != 0 => {
                group.engine.pinned_page_maker().map(Some)
            }
            Self::Stream(engine) => StepEngine::snapshot_page_maker(&**engine),
            Self::StreamSpan(span) => StepEngine::snapshot_page_maker(&**span),
            Self::Nano(engine) => StepEngine::snapshot_page_maker(&**engine),
            _ => Ok(None),
        }
    }

    fn snapshot_record_page(&self) -> Result<Option<crate::driver::DeviceBuffer>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_record_page(&**engine),
            _ => Ok(None),
        }
    }

    fn device_free_bytes(&self) -> Result<u64, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::device_free_bytes(&**engine),
            _ => Ok(0),
        }
    }

    fn snapshot_slot_record(
        &self,
        slot: usize,
        into: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_slot_record(&**engine, slot, into),
            _ => Ok(None),
        }
    }

    fn restore_slot_record(
        &self,
        slot: usize,
        from: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::restore_slot_record(&**engine, slot, from),
            _ => Ok(None),
        }
    }

    fn snapshot_slot_async(
        &self,
        slot: usize,
        into: &Arc<crate::driver::PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_slot_async(&**engine, slot, into),
            Self::Group(group) => group
                .engine
                .snapshot_slot_async(slot, into)
                .map(|copy| Some(SnapshotCopy::Group(copy))),
            Self::Stream(engine) => StepEngine::snapshot_slot_async(&**engine, slot, into),
            Self::StreamSpan(span) => StepEngine::snapshot_slot_async(&**span, slot, into),
            Self::Nano(engine) => StepEngine::snapshot_slot_async(&**engine, slot, into),
            _ => Ok(None),
        }
    }

    fn interior_snapshots(&self) -> bool {
        match self {
            Self::Card(engine) => StepEngine::interior_snapshots(&**engine),
            Self::Nano(engine) => StepEngine::interior_snapshots(&**engine),
            Self::Group(group) => group.engine.interior_snapshots(),
            _ => false,
        }
    }

    fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
        match self {
            Self::Card(engine) => StepEngine::interior_rows(&**engine, slot, position),
            Self::Nano(engine) => StepEngine::interior_rows(&**engine, slot, position),
            Self::Group(group) => group.engine.interior_rows(slot, position),
            _ => None,
        }
    }

    fn stands_in_a_prompt(&self, slot: usize) -> bool {
        match self {
            Self::Nano(engine) => StepEngine::stands_in_a_prompt(&**engine, slot),
            _ => true,
        }
    }

    fn ends_decoded(&mut self, slot: usize) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::ends_decoded(&mut **engine, slot),
            _ => Ok(()),
        }
    }

    fn snapshot_interior(&self, slot: usize, rows: u32) -> Result<Vec<u8>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_interior(&**engine, slot, rows),
            Self::Nano(engine) => StepEngine::snapshot_interior(&**engine, slot, rows),
            Self::Group(group) => group.engine.snapshot_interior(slot, rows),
            _ => Err(EngineError("no snapshot inside a pass".into())),
        }
    }

    fn snapshot_interior_async(
        &self,
        slot: usize,
        rows: u32,
        into: &Arc<crate::driver::PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_interior_async(&**engine, slot, rows, into),
            Self::Nano(engine) => StepEngine::snapshot_interior_async(&**engine, slot, rows, into),
            Self::Group(group) => group
                .engine
                .snapshot_interior_async(slot, rows, into)
                .map(|copy| Some(SnapshotCopy::Group(copy))),
            _ => Ok(None),
        }
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Dense(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Encoder(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::PostNorm(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Whisper(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::VoxCpm2(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Nano(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Stream(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::StreamSpan(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::StreamGroup(engine) => StepEngine::snapshot_slot(&engine.engine, slot),
            Self::Vision(engine) => StepEngine::snapshot_slot(&**engine, slot),
            Self::Group(group) => group.engine.snapshot_slot(slot),
            Self::DenseGroup(group) => group.engine.reset_slot(slot).map(|()| Vec::new()),
        }
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::snapshot_slot_window(&**engine, slot, offset, window),
            Self::Dense(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::Encoder(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::PostNorm(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::Whisper(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::VoxCpm2(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::Nano(engine) => StepEngine::snapshot_slot_window(&**engine, slot, offset, window),
            Self::Stream(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::StreamSpan(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::StreamGroup(engine) => {
                StepEngine::snapshot_slot_window(&engine.engine, slot, offset, window)
            }
            Self::Vision(engine) => {
                StepEngine::snapshot_slot_window(&**engine, slot, offset, window)
            }
            Self::Group(group) => group.engine.snapshot_slot_window(slot, offset, window),
            Self::DenseGroup(group) => {
                group.engine.reset_slot(slot)?;
                crate::plugin::empty_page_window(offset, window)
            }
        }
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Dense(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Encoder(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::PostNorm(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Whisper(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::VoxCpm2(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Nano(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Stream(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::StreamSpan(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::StreamGroup(engine) => StepEngine::restore_slot(&engine.engine, slot, page),
            Self::Vision(engine) => StepEngine::restore_slot(&**engine, slot, page),
            Self::Group(group) => group.engine.restore_slot(slot, page),
            Self::DenseGroup(group) => {
                group.engine.reset_slot(slot)?;
                if page.is_empty() {
                    Ok(())
                } else {
                    Err(EngineError("a snapshot page of another size".into()))
                }
            }
        }
    }

    fn restore_slot_async(
        &self,
        slot: usize,
        from: &Arc<crate::driver::PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::restore_slot_async(&**engine, slot, from),
            Self::Group(group) => group
                .engine
                .restore_slot_async(slot, from)
                .map(|copy| Some(SnapshotCopy::Group(copy))),
            Self::Stream(engine) => StepEngine::restore_slot_async(&**engine, slot, from),
            Self::StreamSpan(span) => StepEngine::restore_slot_async(&**span, slot, from),
            Self::Nano(engine) => StepEngine::restore_slot_async(&**engine, slot, from),
            _ => Ok(None),
        }
    }

    fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Dense(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Encoder(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::PostNorm(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Whisper(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::VoxCpm2(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Nano(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Stream(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::StreamSpan(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::StreamGroup(engine) => StepEngine::enable_verify(&mut engine.engine, lanes),
            Self::Vision(engine) => StepEngine::enable_verify(&mut **engine, lanes),
            Self::Group(group) => group.told(|engine| engine.enable_verify(lanes)),
            // nothing to allocate: a verify pass is the ordinary decode step over the proposed rows
            Self::DenseGroup(_) => Ok(()),
        }
    }

    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Dense(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Encoder(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::PostNorm(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Whisper(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::VoxCpm2(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Nano(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Stream(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::StreamSpan(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::StreamGroup(engine) => StepEngine::verify_step(&mut engine.engine, runs),
            Self::Vision(engine) => StepEngine::verify_step(&mut **engine, runs),
            Self::Group(group) => group.told(|engine| engine.verify_step(runs)),
            // each rank's verify: the decode step over the proposed rows, its drafter share noting the runs
            Self::DenseGroup(group) => group.told(|engine| engine.verify_step(runs)),
        }
    }

    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Dense(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Encoder(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::PostNorm(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Whisper(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::VoxCpm2(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Nano(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Stream(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::StreamSpan(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::StreamGroup(engine) => StepEngine::commit_verified(&mut engine.engine, commits),
            Self::Vision(engine) => StepEngine::commit_verified(&mut **engine, commits),
            Self::Group(group) => group.told(|engine| engine.commit_verified(commits)),
            Self::DenseGroup(group) => {
                commits
                    .iter()
                    .try_for_each(|&(slot, _)| group.engine.reset_slot(slot as usize))?;
                group.engine.commit_verified(commits)
            }
        }
    }

    fn cancel_verify(&mut self, slot: u32) {
        match self {
            Self::Card(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Dense(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Encoder(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::PostNorm(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Whisper(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::VoxCpm2(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Nano(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::cancel_verify(&mut engine.engine, slot),
            Self::Vision(engine) => StepEngine::cancel_verify(&mut **engine, slot),
            Self::Group(group) => group.engine.cancel_verify(slot),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::cancel_verify(rank, slot)),
        }
    }

    fn attach_dflash(
        &mut self,
        shape: &DFlashShape,
        projections: tenta_execution_artifact::DFlashEncoding,
        image: &[u8],
    ) -> Result<(), EngineError> {
        let p = projections;
        match self {
            Self::Card(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Dense(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Encoder(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::PostNorm(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Whisper(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::VoxCpm2(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Nano(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Stream(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::StreamSpan(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::StreamGroup(engine) => {
                StepEngine::attach_dflash(&mut engine.engine, shape, p, image)
            }
            Self::Vision(engine) => StepEngine::attach_dflash(&mut **engine, shape, p, image),
            Self::Group(group) => {
                crate::plugin::serving::q8_projections_only(p)?;
                group.engine.attach_dflash(shape, image)
            }
            // The dense program checks its own shape and projection encoding before cutting the image.
            Self::DenseGroup(group) => {
                group.told(|engine| engine.attach_layered_drafter(shape, p, image))
            }
        }
    }

    fn attach_head(&mut self, head: &NanoMtpHead, image: &[u8]) -> Result<(), EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::attach_head(&mut **engine, head, image),
            _ => Err(EngineError(
                "no prediction head drafts for this model".into(),
            )),
        }
    }

    fn detach_dflash(&mut self) {
        match self {
            Self::Card(engine) => StepEngine::detach_dflash(&mut **engine),
            Self::Dense(engine) => StepEngine::detach_dflash(&mut **engine),
            Self::Nano(engine) => StepEngine::detach_dflash(&mut **engine),
            Self::Stream(engine) => StepEngine::detach_dflash(&mut **engine),
            Self::StreamSpan(engine) => StepEngine::detach_dflash(&mut **engine),
            Self::StreamGroup(engine) => StepEngine::detach_dflash(&mut engine.engine),
            Self::Group(group) => group.engine.detach_dflash(),
            Self::DenseGroup(group) => group.engine.detach_layered_drafter(),
            _ => {}
        }
    }

    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        match self {
            Self::Card(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Dense(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Encoder(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::PostNorm(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Whisper(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::VoxCpm2(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Nano(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Stream(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::StreamSpan(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::StreamGroup(engine) => {
                StepEngine::dflash_can_draft(&engine.engine, slot, positions)
            }
            Self::Vision(engine) => StepEngine::dflash_can_draft(&**engine, slot, positions),
            Self::Group(group) => group.engine.dflash_can_draft(slot, positions),
            Self::DenseGroup(group) => group
                .engine
                .all_drafters(|rank| StepEngine::dflash_can_draft(rank, slot, positions)),
        }
    }

    fn dflash_block(&self) -> usize {
        match self {
            Self::Card(engine) => StepEngine::dflash_block(&**engine),
            Self::Dense(engine) => StepEngine::dflash_block(&**engine),
            Self::Encoder(engine) => StepEngine::dflash_block(&**engine),
            Self::PostNorm(engine) => StepEngine::dflash_block(&**engine),
            Self::Whisper(engine) => StepEngine::dflash_block(&**engine),
            Self::VoxCpm2(engine) => StepEngine::dflash_block(&**engine),
            Self::Nano(engine) => StepEngine::dflash_block(&**engine),
            Self::Stream(engine) => StepEngine::dflash_block(&**engine),
            Self::StreamSpan(engine) => StepEngine::dflash_block(&**engine),
            Self::StreamGroup(engine) => StepEngine::dflash_block(&engine.engine),
            Self::Vision(engine) => StepEngine::dflash_block(&**engine),
            Self::Group(group) => group.engine.dflash_block(),
            Self::DenseGroup(group) => group.engine.head_rank().map_or(0, StepEngine::dflash_block),
        }
    }

    fn dflash_start_at(&mut self, slot: usize, position: usize) {
        match self {
            Self::Card(engine) => StepEngine::dflash_start_at(&mut **engine, slot, position),
            Self::Dense(engine) => StepEngine::dflash_start_at(&mut **engine, slot, position),
            Self::Nano(engine) => StepEngine::dflash_start_at(&mut **engine, slot, position),
            Self::Stream(engine) => StepEngine::dflash_start_at(&mut **engine, slot, position),
            Self::StreamSpan(engine) => StepEngine::dflash_start_at(&mut **engine, slot, position),
            Self::StreamGroup(engine) => {
                StepEngine::dflash_start_at(&mut engine.engine, slot, position)
            }
            Self::Group(group) => group.engine.dflash_start_at(slot, position),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_start_at(rank, slot, position)),
            _ => {}
        }
    }

    fn dflash_admitted(&mut self, admitted: usize) {
        if let Self::Group(group) = self {
            group.engine.set_admitted(admitted);
        }
    }

    fn dflash_release(&mut self, slot: usize) {
        match self {
            Self::Card(engine) => StepEngine::dflash_release(&mut **engine, slot),
            Self::Dense(engine) => StepEngine::dflash_release(&mut **engine, slot),
            Self::Nano(engine) => StepEngine::dflash_release(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::dflash_release(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::dflash_release(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::dflash_release(&mut engine.engine, slot),
            Self::Group(group) => group.engine.dflash_release(slot),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_release(rank, slot)),
            _ => {}
        }
    }

    fn dflash_cut_to(&mut self, slot: usize, positions: usize) {
        match self {
            Self::Dense(engine) => StepEngine::dflash_cut_to(&mut **engine, slot, positions),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_cut_to(rank, slot, positions)),
            _ => {}
        }
    }

    fn dflash_let_go(&mut self, slot: usize) {
        match self {
            Self::Card(engine) => StepEngine::dflash_let_go(&mut **engine, slot),
            Self::Dense(engine) => StepEngine::dflash_let_go(&mut **engine, slot),
            Self::Nano(engine) => StepEngine::dflash_let_go(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::dflash_let_go(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::dflash_let_go(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::dflash_let_go(&mut engine.engine, slot),
            Self::Group(group) => group.engine.dflash_let_go(slot),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_let_go(rank, slot)),
            _ => {}
        }
    }

    fn dflash_keep_fed(&mut self, slot: usize, on: bool) {
        match self {
            Self::Dense(engine) => StepEngine::dflash_keep_fed(&mut **engine, slot, on),
            Self::Stream(engine) => StepEngine::dflash_keep_fed(&mut **engine, slot, on),
            Self::StreamSpan(engine) => StepEngine::dflash_keep_fed(&mut **engine, slot, on),
            Self::StreamGroup(engine) => {
                StepEngine::dflash_keep_fed(&mut engine.engine, slot, on);
            }
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_keep_fed(rank, slot, on)),
            _ => {}
        }
    }

    fn dflash_take_in(&mut self, slot: usize) {
        match self {
            Self::Card(engine) => StepEngine::dflash_take_in(&mut **engine, slot),
            Self::Dense(engine) => StepEngine::dflash_take_in(&mut **engine, slot),
            Self::Nano(engine) => StepEngine::dflash_take_in(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::dflash_take_in(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::dflash_take_in(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::dflash_take_in(&mut engine.engine, slot),
            Self::Group(group) => group.engine.dflash_take_in(slot),
            Self::DenseGroup(group) => group
                .engine
                .every_drafter(|rank| StepEngine::dflash_take_in(rank, slot)),
            _ => {}
        }
    }

    fn dflash_chain_refusal(&self, slot: usize, position: usize) -> Option<&'static str> {
        match self {
            Self::Dense(engine) => StepEngine::dflash_chain_refusal(&**engine, slot, position),
            Self::Stream(engine) => StepEngine::dflash_chain_refusal(&**engine, slot, position),
            Self::StreamSpan(engine) => StepEngine::dflash_chain_refusal(&**engine, slot, position),
            Self::StreamGroup(engine) => {
                StepEngine::dflash_chain_refusal(&engine.engine, slot, position)
            }
            Self::DenseGroup(group) => group
                .engine
                .head_rank()
                .and_then(|rank| StepEngine::dflash_chain_refusal(rank, slot, position)),
            _ => None,
        }
    }

    fn dflash_expect(&mut self, slot: usize, first: usize, tokens: &[u32], greedy: Option<&[u32]>) {
        match self {
            Self::Dense(engine) => {
                StepEngine::dflash_expect(&mut **engine, slot, first, tokens, greedy);
            }
            Self::Stream(engine) => {
                StepEngine::dflash_expect(&mut **engine, slot, first, tokens, greedy);
            }
            Self::StreamSpan(engine) => {
                StepEngine::dflash_expect(&mut **engine, slot, first, tokens, greedy);
            }
            Self::StreamGroup(engine) => {
                StepEngine::dflash_expect(&mut engine.engine, slot, first, tokens, greedy);
            }
            Self::DenseGroup(group) => group.engine.every_drafter(|rank| {
                StepEngine::dflash_expect(rank, slot, first, tokens, greedy);
            }),
            _ => {}
        }
    }

    fn dflash_expect_after(&mut self, slot: usize, position: usize, pick: u32) {
        match self {
            Self::Dense(engine) => {
                StepEngine::dflash_expect_after(&mut **engine, slot, position, pick);
            }
            Self::Stream(engine) => {
                StepEngine::dflash_expect_after(&mut **engine, slot, position, pick);
            }
            Self::StreamSpan(engine) => {
                StepEngine::dflash_expect_after(&mut **engine, slot, position, pick);
            }
            Self::StreamGroup(engine) => {
                StepEngine::dflash_expect_after(&mut engine.engine, slot, position, pick);
            }
            Self::DenseGroup(group) => group.engine.every_drafter(|rank| {
                StepEngine::dflash_expect_after(rank, slot, position, pick);
            }),
            _ => {}
        }
    }

    fn dflash_drafts_one_seat_a_pass(&self) -> bool {
        match self {
            Self::Dense(engine) => StepEngine::dflash_drafts_one_seat_a_pass(&**engine),
            Self::Nano(engine) => StepEngine::dflash_drafts_one_seat_a_pass(&**engine),
            Self::Stream(engine) => StepEngine::dflash_drafts_one_seat_a_pass(&**engine),
            Self::StreamSpan(engine) => StepEngine::dflash_drafts_one_seat_a_pass(&**engine),
            Self::StreamGroup(engine) => StepEngine::dflash_drafts_one_seat_a_pass(&engine.engine),
            Self::DenseGroup(_) => false,
            _ => true,
        }
    }

    fn dflash_ring_held(&self, slot: usize) -> bool {
        match self {
            Self::Card(engine) => engine.dflash_ring_held(slot),
            _ => false,
        }
    }

    fn dflash_take_ring(&mut self, slot: usize) -> bool {
        match self {
            Self::Card(engine) => engine.dflash_take_ring(slot),
            _ => false,
        }
    }

    // a tensor group's ranks are never one budget: their rings are counted at attach, no records of `P`
    fn dflash_ring_room_wanted(&self, slots: &[usize]) -> u64 {
        match self {
            Self::Card(engine) => engine.dflash_ring_room_wanted(slots),
            _ => 0,
        }
    }

    fn dflash_note_idle(&mut self, idle: &[usize]) {
        if let Self::Card(engine) = self {
            engine.dflash_note_idle(idle);
        }
    }

    // a tensor group's ranks take their lanes a pass, as one card's today
    fn verify_note_promise(&mut self, slot: usize, drafting: bool) -> bool {
        match self {
            Self::Card(engine) => engine.verify_note_promise(slot, drafting),
            Self::Nano(engine) => engine.verify_note_promise(slot, drafting),
            _ => true,
        }
    }

    fn dflash_context_mark(&self, slot: usize) -> Option<[usize; 3]> {
        match self {
            Self::Card(engine) => engine.dflash_context_mark(slot),
            _ => None,
        }
    }

    // a shared drafter's contexts: Gemma 4's beside the dense engine on one card, Qwen4's beside the stream engine
    fn drafter_contexts_wanted(&self, promised: &[usize]) -> u64 {
        match self {
            Self::Dense(engine) => StepEngine::drafter_contexts_wanted(&**engine, promised),
            Self::Stream(engine) => StepEngine::drafter_contexts_wanted(&**engine, promised),
            Self::StreamSpan(engine) => StepEngine::drafter_contexts_wanted(&**engine, promised),
            Self::StreamGroup(engine) => {
                StepEngine::drafter_contexts_wanted(&engine.engine, promised)
            }
            _ => 0,
        }
    }

    fn back_drafter_contexts(&mut self, promised: &[usize]) -> bool {
        match self {
            Self::Dense(engine) => StepEngine::back_drafter_contexts(&mut **engine, promised),
            Self::Stream(engine) => StepEngine::back_drafter_contexts(&mut **engine, promised),
            Self::StreamSpan(engine) => StepEngine::back_drafter_contexts(&mut **engine, promised),
            Self::StreamGroup(engine) => {
                StepEngine::back_drafter_contexts(&mut engine.engine, promised)
            }
            _ => true,
        }
    }

    fn drafter_spare_context_bytes(&self) -> u64 {
        match self {
            Self::Dense(engine) => StepEngine::drafter_spare_context_bytes(&**engine),
            Self::Stream(engine) => StepEngine::drafter_spare_context_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::drafter_spare_context_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::drafter_spare_context_bytes(&engine.engine),
            _ => 0,
        }
    }

    fn drafter_leave_out(&mut self, seat: usize, out: bool) -> bool {
        match self {
            Self::Dense(engine) => StepEngine::drafter_leave_out(&mut **engine, seat, out),
            Self::Stream(engine) => StepEngine::drafter_leave_out(&mut **engine, seat, out),
            Self::StreamSpan(engine) => StepEngine::drafter_leave_out(&mut **engine, seat, out),
            Self::StreamGroup(engine) => {
                StepEngine::drafter_leave_out(&mut engine.engine, seat, out)
            }
            _ => false,
        }
    }

    fn give_back_drafter_contexts(&mut self) -> Result<u64, EngineError> {
        match self {
            Self::Dense(engine) => StepEngine::give_back_drafter_contexts(&mut **engine),
            Self::Stream(engine) => StepEngine::give_back_drafter_contexts(&mut **engine),
            Self::StreamSpan(engine) => StepEngine::give_back_drafter_contexts(&mut **engine),
            Self::StreamGroup(engine) => StepEngine::give_back_drafter_contexts(&mut engine.engine),
            _ => Ok(0),
        }
    }

    // a tensor group's and a span's rings are counted at attach: no spare records of `P`
    fn dflash_spare_ring_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => engine.dflash_spare_ring_bytes(),
            _ => 0,
        }
    }

    fn dflash_give_back_spare_rings(&self) -> Result<u64, EngineError> {
        match self {
            Self::Card(engine) => engine.dflash_give_back_spare_rings(),
            _ => Ok(0),
        }
    }

    fn dflash_trim_spare_rings(&self) -> u64 {
        match self {
            Self::Card(engine) => engine.dflash_trim_spare_rings(),
            _ => 0,
        }
    }

    fn dflash_draft(
        &mut self,
        seat: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held),
            Self::Dense(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::Encoder(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::PostNorm(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::Whisper(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::VoxCpm2(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::Nano(engine) => StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held),
            Self::Stream(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::StreamSpan(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::StreamGroup(engine) => {
                StepEngine::dflash_draft(&mut engine.engine, seat, anchor, want, held)
            }
            Self::Vision(engine) => {
                StepEngine::dflash_draft(&mut **engine, seat, anchor, want, held)
            }
            Self::Group(group) => group.engine.dflash_draft_one(seat, anchor, want),
            Self::DenseGroup(group) => {
                let position = held.get(seat as usize).copied().ok_or_else(|| {
                    EngineError(format!("seat {seat} is outside the drafter's seats"))
                })?;
                group.told(|engine| engine.layered_draft(seat as usize, position, anchor, want))
            }
        }
    }

    fn speech_patches(&self) -> Option<tenta_device::plugin::repr::SpeechPatchesInfoRepr> {
        match self {
            Self::VoxCpm2(engine) => StepEngine::speech_patches(&**engine),
            Self::Nano(engine) => StepEngine::speech_patches(&**engine),
            _ => None,
        }
    }

    fn encode_reference(&self, samples: &[f32]) -> Result<Vec<f32>, EngineError> {
        match self {
            Self::VoxCpm2(engine) => StepEngine::encode_reference(&**engine, samples),
            Self::Nano(engine) => StepEngine::encode_reference(&**engine, samples),
            _ => Err(EngineError(
                "a reference encoder is not built for this engine".into(),
            )),
        }
    }

    fn speech_seat(&self, slot: usize) -> Option<crate::plugin::SpeechSeat> {
        match self {
            Self::VoxCpm2(engine) => StepEngine::speech_seat(&**engine, slot),
            Self::Nano(engine) => StepEngine::speech_seat(&**engine, slot),
            _ => None,
        }
    }

    fn prefill_speech(
        &mut self,
        rows: &[(usize, &tenta_device::plugin::repr::SpeechPrefill)],
    ) -> Result<(), EngineError> {
        match self {
            Self::VoxCpm2(engine) => StepEngine::prefill_speech(&mut **engine, rows),
            Self::Nano(engine) => StepEngine::prefill_speech(&mut **engine, rows),
            _ => Err(EngineError(
                "a speech prompt is not built for this engine".into(),
            )),
        }
    }

    fn step_speech(
        &mut self,
        rows: &[(usize, u32, &[f32])],
    ) -> Result<Vec<Result<(Vec<f32>, u32), EngineError>>, EngineError> {
        match self {
            Self::VoxCpm2(engine) => StepEngine::step_speech(&mut **engine, rows),
            Self::Nano(engine) => StepEngine::step_speech(&mut **engine, rows),
            _ => Err(EngineError(
                "a speech step is not built for this engine".into(),
            )),
        }
    }

    fn speech_region(&self) -> Option<crate::plugin::NvidiaSpeechRegion> {
        match self {
            Self::Whisper(engine) => StepEngine::speech_region(&**engine),
            Self::Stream(engine) => StepEngine::speech_region(&**engine),
            Self::StreamSpan(engine) => StepEngine::speech_region(&**engine),
            Self::StreamGroup(engine) => StepEngine::speech_region(&engine.engine),
            Self::Vision(engine) => StepEngine::speech_region(&**engine),
            _ => None,
        }
    }

    fn encode_image(
        &mut self,
        slot: usize,
        grid: [usize; 2],
        values: &[f32],
        budget: Option<std::time::Duration>,
    ) -> Result<Option<usize>, EngineError> {
        match self {
            Self::Vision(engine) => {
                StepEngine::encode_image(&mut **engine, slot, grid, values, budget)
            }
            _ => Err(EngineError(
                "an image encoder is not built for this engine".into(),
            )),
        }
    }

    fn encode_features(
        &mut self,
        slot: usize,
        bins: usize,
        frames: usize,
        values: &[f32],
    ) -> Result<usize, EngineError> {
        match self {
            Self::Whisper(engine) => {
                StepEngine::encode_features(&mut **engine, slot, bins, frames, values)
            }
            Self::Vision(engine) => {
                StepEngine::encode_features(&mut **engine, slot, bins, frames, values)
            }
            _ => Err(EngineError(
                "a speech encoder is not built for this engine".into(),
            )),
        }
    }

    fn window_rows(&self, grid: [usize; 2]) -> usize {
        match self {
            Self::Vision(engine) => StepEngine::window_rows(&**engine, grid),
            _ => 0,
        }
    }

    fn region_most_rows(&self) -> usize {
        match self {
            Self::Vision(engine) => StepEngine::region_most_rows(&**engine),
            _ => 0,
        }
    }

    fn region_rows(&self, slot: usize) -> usize {
        match self {
            Self::Vision(engine) => StepEngine::region_rows(&**engine, slot),
            _ => 0,
        }
    }

    fn has_cross(&self, slot: usize) -> bool {
        match self {
            Self::Whisper(engine) => StepEngine::has_cross(&**engine, slot),
            Self::Stream(engine) => StepEngine::has_cross(&**engine, slot),
            Self::StreamSpan(engine) => StepEngine::has_cross(&**engine, slot),
            Self::StreamGroup(engine) => StepEngine::has_cross(&engine.engine, slot),
            Self::Vision(engine) => StepEngine::has_cross(&**engine, slot),
            _ => false,
        }
    }

    fn drop_cross(&mut self, slot: usize) -> Result<(), EngineError> {
        match self {
            Self::Whisper(engine) => StepEngine::drop_cross(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::drop_cross(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::drop_cross(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::drop_cross(&mut engine.engine, slot),
            Self::Vision(engine) => StepEngine::drop_cross(&mut **engine, slot),
            _ => Ok(()),
        }
    }

    fn stage_side_rows(
        &mut self,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> Result<(), EngineError> {
        match self {
            Self::Stream(engine) => StepEngine::stage_side_rows(&mut **engine, rows),
            Self::StreamSpan(engine) => StepEngine::stage_side_rows(&mut **engine, rows),
            Self::StreamGroup(engine) => StepEngine::stage_side_rows(&mut engine.engine, rows),
            _ => Err(EngineError("this model's step reads no side rows".into())),
        }
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        match self {
            Self::Card(engine) => StepEngine::acquire_state(&**engine, slot),
            Self::Stream(engine) => StepEngine::acquire_state(&**engine, slot),
            Self::StreamSpan(engine) => StepEngine::acquire_state(&**engine, slot),
            Self::StreamGroup(engine) => StepEngine::acquire_state(&engine.engine, slot),
            Self::Group(group) => group.engine.acquire_state_page(slot),
            Self::VoxCpm2(engine) => StepEngine::acquire_state(&**engine, slot),
            Self::Nano(engine) => StepEngine::acquire_state(&**engine, slot),
            _ => Ok(()),
        }
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        match self {
            Self::Card(engine) => StepEngine::state_pages_missing(&**engine, seats),
            Self::Stream(engine) => StepEngine::state_pages_missing(&**engine, seats),
            Self::StreamSpan(engine) => StepEngine::state_pages_missing(&**engine, seats),
            Self::StreamGroup(engine) => StepEngine::state_pages_missing(&engine.engine, seats),
            Self::Group(group) => group.engine.state_pages_missing(seats),
            Self::VoxCpm2(engine) => StepEngine::state_pages_missing(&**engine, seats),
            Self::Nano(engine) => StepEngine::state_pages_missing(&**engine, seats),
            _ => 0,
        }
    }

    fn state_pages_free(&self) -> usize {
        match self {
            Self::Card(engine) => StepEngine::state_pages_free(&**engine),
            Self::Stream(engine) => StepEngine::state_pages_free(&**engine),
            Self::StreamSpan(engine) => StepEngine::state_pages_free(&**engine),
            Self::StreamGroup(engine) => StepEngine::state_pages_free(&engine.engine),
            Self::Group(group) => group.engine.state_pages_free().1,
            Self::VoxCpm2(engine) => StepEngine::state_pages_free(&**engine),
            Self::Nano(engine) => StepEngine::state_pages_free(&**engine),
            _ => usize::MAX,
        }
    }

    /// The hybrid or the stream engine's spare pages on one card; a tensor group is never one budget.
    fn state_pages_spare(&self) -> usize {
        match self {
            Self::Card(engine) => StepEngine::state_pages_spare(&**engine),
            Self::Stream(engine) => StepEngine::state_pages_spare(&**engine),
            Self::StreamSpan(engine) => StepEngine::state_pages_spare(&**engine),
            Self::StreamGroup(engine) => StepEngine::state_pages_spare(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::state_pages_spare(&**engine),
            Self::Nano(engine) => StepEngine::state_pages_spare(&**engine),
            _ => 0,
        }
    }

    fn state_page_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::state_page_bytes(&**engine),
            Self::Stream(engine) => StepEngine::state_page_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::state_page_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::state_page_bytes(&engine.engine),
            Self::Group(group) => group.engine.state_page_bytes(),
            Self::VoxCpm2(engine) => StepEngine::state_page_bytes(&**engine),
            Self::Nano(engine) => StepEngine::state_page_bytes(&**engine),
            _ => 0,
        }
    }

    // one card's pages answer through the shared demand over its page table; a group's ranks by the count (the default)
    fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::state_records_still_wanted(&**engine, promised),
            Self::Stream(engine) => StepEngine::state_records_still_wanted(&**engine, promised),
            Self::StreamSpan(engine) => StepEngine::state_records_still_wanted(&**engine, promised),
            Self::StreamGroup(engine) => {
                StepEngine::state_records_still_wanted(&engine.engine, promised)
            }
            Self::Nano(engine) => StepEngine::state_records_still_wanted(&**engine, promised),
            _ => (self
                .state_pages_missing(promised)
                .saturating_sub(self.state_pages_spare()) as u64)
                .saturating_mul(self.state_page_bytes()),
        }
    }

    fn one_budget_state_mapped(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::one_budget_state_mapped(&**engine),
            Self::Dense(engine) => StepEngine::one_budget_state_mapped(&**engine),
            Self::Stream(engine) => StepEngine::one_budget_state_mapped(&**engine),
            Self::StreamSpan(engine) => StepEngine::one_budget_state_mapped(&**engine),
            Self::StreamGroup(engine) => StepEngine::one_budget_state_mapped(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::one_budget_state_mapped(&**engine),
            Self::Nano(engine) => StepEngine::one_budget_state_mapped(&**engine),
            _ => 0,
        }
    }

    fn one_budget_ring_record(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::one_budget_ring_record(&**engine),
            _ => 0,
        }
    }

    fn one_budget_shadow_record(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::one_budget_shadow_record(&**engine),
            Self::Stream(engine) => StepEngine::one_budget_shadow_record(&**engine),
            Self::StreamSpan(engine) => StepEngine::one_budget_shadow_record(&**engine),
            Self::StreamGroup(engine) => StepEngine::one_budget_shadow_record(&engine.engine),
            _ => 0,
        }
    }

    fn drafter_ring_record_bytes(&self, shape: &DFlashShape) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::drafter_ring_record_bytes(&**engine, shape),
            _ => 0,
        }
    }

    fn pool_mapped_blocks(&self) -> usize {
        match self {
            Self::Card(engine) => StepEngine::pool_mapped_blocks(&**engine),
            Self::Dense(engine) => StepEngine::pool_mapped_blocks(&**engine),
            Self::Stream(engine) => StepEngine::pool_mapped_blocks(&**engine),
            Self::StreamSpan(engine) => StepEngine::pool_mapped_blocks(&**engine),
            Self::StreamGroup(engine) => StepEngine::pool_mapped_blocks(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::pool_mapped_blocks(&**engine),
            Self::Nano(engine) => StepEngine::pool_mapped_blocks(&**engine),
            _ => 0,
        }
    }

    /// The hybrid, the dense or the stream engine's device on one card; none for a tensor group (never one budget) or an
    /// encoder.
    fn pool_device(
        &mut self,
        in_flight: tenta_pool_runtime::InFlight,
    ) -> crate::plugin::serving::ServedPoolDevice<'_> {
        match self {
            Self::Card(engine) => StepEngine::pool_device(&mut **engine, in_flight),
            Self::Dense(engine) => StepEngine::pool_device(&mut **engine, in_flight),
            Self::Stream(engine) => StepEngine::pool_device(&mut **engine, in_flight),
            Self::StreamSpan(engine) => StepEngine::pool_device(&mut **engine, in_flight),
            Self::StreamGroup(engine) => StepEngine::pool_device(&mut engine.engine, in_flight),
            Self::Nano(engine) => StepEngine::pool_device(&mut **engine, in_flight),
            _ => crate::plugin::serving::ServedPoolDevice::None,
        }
    }

    /// The hybrid or the dense engine's card record of steps in flight; none for a tower (it runs every step at its
    /// enqueue, so it never holds one on the card) or a tensor group (its pool reaches no card's copy queue: `pool_device` answers none). No `_`
    /// arm: a new variant states its answer.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        match self {
            Self::Card(engine) => StepEngine::card_steps(&**engine),
            Self::Dense(engine) => StepEngine::card_steps(&**engine),
            Self::Encoder(_)
            | Self::PostNorm(_)
            | Self::Whisper(_)
            | Self::VoxCpm2(_)
            | Self::Nano(_)
            | Self::Stream(_)
            | Self::StreamSpan(_)
            | Self::StreamGroup(_)
            | Self::Vision(_)
            | Self::Group(_)
            | Self::DenseGroup(_) => None,
        }
    }

    /// The hybrid, the dense or the stream engine's card transfer on one card; none for every other engine.
    fn card_transfer(&mut self) -> Option<crate::engine::transfer::CardLender<'_>> {
        match self {
            Self::Card(engine) => StepEngine::card_transfer(&mut **engine),
            Self::Dense(engine) => StepEngine::card_transfer(&mut **engine),
            Self::Stream(engine) => StepEngine::card_transfer(&mut **engine),
            _ => None,
        }
    }

    fn card_transfers(&mut self) -> Option<crate::engine::transfer_ranks::CardLenders<'_>> {
        if let Self::Nano(engine) = self {
            return StepEngine::card_transfers(&mut **engine);
        }
        let card = self.card_transfer()?;
        crate::engine::transfer_ranks::CardLenders::of(vec![card])
    }

    fn moves_prefixes_alone(&self) -> bool {
        matches!(self, Self::Nano(engine) if StepEngine::moves_prefixes_alone(&**engine))
    }

    fn discard_imported_state(&mut self, seat: usize) -> Result<(), EngineError> {
        if let Self::Nano(engine) = self {
            return StepEngine::discard_imported_state(&mut **engine, seat);
        }
        Ok(())
    }

    fn image_engine(&self) -> u32 {
        if let Self::Nano(engine) = self {
            return StepEngine::image_engine(&**engine);
        }
        if self.snapshot_page_bytes() == 0 {
            tenta_pool_runtime::transfer::ENGINE_DENSE
        } else {
            tenta_pool_runtime::transfer::ENGINE_MIXED
        }
    }

    fn state_page_spots(&self, slot: usize) -> Option<Vec<(u64, u64)>> {
        match self {
            Self::Card(engine) => StepEngine::state_page_spots(&**engine, slot),
            Self::Stream(engine) => StepEngine::state_page_spots(&**engine, slot),
            _ => None,
        }
    }

    fn take_state_page_spots(&self, slot: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        match self {
            Self::Card(engine) => StepEngine::take_state_page_spots(&**engine, slot),
            Self::Stream(engine) => StepEngine::take_state_page_spots(&**engine, slot),
            Self::Nano(engine) => StepEngine::take_state_page_spots(&**engine, slot),
            _ => Err(EngineError("this engine keeps no state pages".into())),
        }
    }

    /// The hybrid, the dense or the stream engine's extents on one card; none for every other engine (no pool device).
    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        match self {
            Self::Card(engine) => StepEngine::pool_extents(&**engine),
            Self::Dense(engine) => StepEngine::pool_extents(&**engine),
            Self::Stream(engine) => StepEngine::pool_extents(&**engine),
            Self::StreamSpan(engine) => StepEngine::pool_extents(&**engine),
            Self::StreamGroup(engine) => StepEngine::pool_extents(&engine.engine),
            Self::Nano(engine) => StepEngine::pool_extents(&**engine),
            _ => None,
        }
    }

    fn maps_its_own_pool(&self) -> bool {
        matches!(self, Self::VoxCpm2(_))
    }

    fn pool_mapped_bytes(&self, block_bytes: u64) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            Self::Dense(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            // the stream engine's arenas of two block sizes, each at its own
            Self::Stream(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            Self::StreamSpan(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            Self::StreamGroup(engine) => StepEngine::pool_mapped_bytes(&engine.engine, block_bytes),
            // the whole-input encoder's pool is its key/value region, mapped as long inputs reach it
            Self::Encoder(engine) => engine.region_mapped_bytes(),
            // the speech engine's reservations, each mapped in whole granules
            Self::VoxCpm2(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            Self::Nano(engine) => StepEngine::pool_mapped_bytes(&**engine, block_bytes),
            _ => u64::try_from(self.pool_mapped_blocks())
                .unwrap_or(u64::MAX)
                .saturating_mul(block_bytes),
        }
    }

    fn trim_state_pages(&self) -> NvidiaResult<usize> {
        match self {
            Self::Card(engine) => StepEngine::trim_state_pages(&**engine),
            Self::Stream(engine) => StepEngine::trim_state_pages(&**engine),
            Self::StreamSpan(engine) => StepEngine::trim_state_pages(&**engine),
            Self::StreamGroup(engine) => StepEngine::trim_state_pages(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::trim_state_pages(&**engine),
            Self::Nano(engine) => StepEngine::trim_state_pages(&**engine),
            _ => Ok(0),
        }
    }

    fn lend_spare_room(&mut self, bytes: u64) {
        if let Self::Nano(engine) = self {
            StepEngine::lend_spare_room(&mut **engine, bytes);
        }
    }

    fn prompt_room_bytes(&self, promised: &[usize]) -> u64 {
        match self {
            Self::Nano(engine) => StepEngine::prompt_room_bytes(&**engine, promised),
            _ => 0,
        }
    }

    fn prompt_room(&self) -> [u64; 2] {
        match self {
            Self::Nano(engine) => StepEngine::prompt_room(&**engine),
            _ => [0; 2],
        }
    }

    fn size_prompt_room(&mut self, bytes: u64) -> Result<bool, EngineError> {
        match self {
            Self::Nano(engine) => StepEngine::size_prompt_room(&mut **engine, bytes),
            _ => Ok(true),
        }
    }

    fn card_free_now(&self) -> Option<u64> {
        match self {
            Self::Card(engine) => StepEngine::card_free_now(&**engine),
            Self::Dense(engine) => engine.card().reported_free().ok(),
            Self::Stream(engine) => StepEngine::card_free_now(&**engine),
            Self::StreamSpan(engine) => StepEngine::card_free_now(&**engine),
            Self::StreamGroup(engine) => StepEngine::card_free_now(&engine.engine),
            // the whole-input encoder's report names its key/value region's maps
            Self::Encoder(engine) => engine.card().reported_free().ok(),
            // the post-norm encoder maps no pool either
            Self::PostNorm(engine) => engine.card().reported_free().ok(),
            Self::Nano(engine) => StepEngine::card_free_now(&**engine),
            _ => None,
        }
    }

    fn one_budget_fixed_slack(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::one_budget_fixed_slack(&**engine),
            Self::Stream(engine) => StepEngine::one_budget_fixed_slack(&**engine),
            Self::StreamSpan(engine) => StepEngine::one_budget_fixed_slack(&**engine),
            Self::StreamGroup(engine) => StepEngine::one_budget_fixed_slack(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::one_budget_fixed_slack(&**engine),
            Self::Nano(engine) => StepEngine::one_budget_fixed_slack(&**engine),
            _ => 0,
        }
    }

    fn lost(&self) -> Option<String> {
        match self {
            Self::Group(group) => group.engine.fenced(),
            Self::DenseGroup(group) => group.engine.fenced(),
            Self::StreamGroup(group) => group.engine.fenced(),
            Self::Nano(engine) => StepEngine::lost(&**engine),
            _ => None,
        }
    }

    fn seat_record_bytes(&self, slot: usize) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::seat_record_bytes(&**engine, slot),
            Self::Stream(engine) => StepEngine::seat_record_bytes(&**engine, slot),
            Self::StreamSpan(engine) => StepEngine::seat_record_bytes(&**engine, slot),
            Self::StreamGroup(engine) => StepEngine::seat_record_bytes(&engine.engine, slot),
            Self::VoxCpm2(engine) => StepEngine::seat_record_bytes(&**engine, slot),
            Self::Nano(engine) => StepEngine::seat_record_bytes(&**engine, slot),
            _ => 0,
        }
    }

    fn next_state_page_map_bytes(&self) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::next_state_page_map_bytes(&**engine),
            Self::Stream(engine) => StepEngine::next_state_page_map_bytes(&**engine),
            Self::StreamSpan(engine) => StepEngine::next_state_page_map_bytes(&**engine),
            Self::StreamGroup(engine) => StepEngine::next_state_page_map_bytes(&engine.engine),
            Self::VoxCpm2(engine) => StepEngine::next_state_page_map_bytes(&**engine),
            Self::Nano(engine) => StepEngine::next_state_page_map_bytes(&**engine),
            _ => 0,
        }
    }

    fn verify_shadows_missing(&self, seats: &[usize]) -> usize {
        match self {
            Self::Card(engine) => StepEngine::verify_shadows_missing(&**engine, seats),
            Self::Stream(engine) => StepEngine::verify_shadows_missing(&**engine, seats),
            Self::StreamSpan(engine) => StepEngine::verify_shadows_missing(&**engine, seats),
            Self::StreamGroup(engine) => StepEngine::verify_shadows_missing(&engine.engine, seats),
            _ => 0,
        }
    }

    fn take_verify_shadows(&self, seats: &[usize]) -> Result<bool, EngineError> {
        match self {
            Self::Stream(engine) => StepEngine::take_verify_shadows(&**engine, seats),
            Self::StreamGroup(engine) => StepEngine::take_verify_shadows(&engine.engine, seats),
            _ => Ok(true),
        }
    }

    fn give_verify_shadows(&self, seats: &[usize]) {
        match self {
            Self::Stream(engine) => StepEngine::give_verify_shadows(&**engine, seats),
            Self::StreamGroup(engine) => StepEngine::give_verify_shadows(&engine.engine, seats),
            _ => {}
        }
    }

    fn cut_map_bytes(&self, seats: &[usize]) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::cut_map_bytes(&**engine, seats),
            Self::Dense(engine) => StepEngine::cut_map_bytes(&**engine, seats),
            Self::Stream(engine) => StepEngine::cut_map_bytes(&**engine, seats),
            _ => 0,
        }
    }

    fn state_takes_map_bytes(&self, takes: usize) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::state_takes_map_bytes(&**engine, takes),
            Self::Stream(engine) => StepEngine::state_takes_map_bytes(&**engine, takes),
            Self::StreamSpan(engine) => StepEngine::state_takes_map_bytes(&**engine, takes),
            Self::StreamGroup(engine) => StepEngine::state_takes_map_bytes(&engine.engine, takes),
            Self::VoxCpm2(engine) => StepEngine::state_takes_map_bytes(&**engine, takes),
            Self::Nano(engine) => StepEngine::state_takes_map_bytes(&**engine, takes),
            _ => 0,
        }
    }

    fn state_verify_records_of(&self, promised: &[usize], seat: usize) -> u64 {
        match self {
            Self::Card(engine) => StepEngine::state_verify_records_of(&**engine, promised, seat),
            Self::Stream(engine) => StepEngine::state_verify_records_of(&**engine, promised, seat),
            Self::StreamSpan(engine) => {
                StepEngine::state_verify_records_of(&**engine, promised, seat)
            }
            Self::StreamGroup(engine) => {
                StepEngine::state_verify_records_of(&engine.engine, promised, seat)
            }
            _ => 0,
        }
    }

    fn state_draft(&self, seat: usize, drafts: bool) {
        match self {
            Self::Card(engine) => StepEngine::state_draft(&**engine, seat, drafts),
            Self::Stream(engine) => StepEngine::state_draft(&**engine, seat, drafts),
            Self::StreamSpan(engine) => StepEngine::state_draft(&**engine, seat, drafts),
            Self::StreamGroup(engine) => StepEngine::state_draft(&engine.engine, seat, drafts),
            _ => {}
        }
    }

    fn state_drafts(&self, seat: usize) -> bool {
        match self {
            Self::Card(engine) => StepEngine::state_drafts(&**engine, seat),
            Self::Stream(engine) => StepEngine::state_drafts(&**engine, seat),
            Self::StreamSpan(engine) => StepEngine::state_drafts(&**engine, seat),
            Self::StreamGroup(engine) => StepEngine::state_drafts(&engine.engine, seat),
            _ => true,
        }
    }

    fn join_device_ledger(
        &mut self,
        p: u64,
    ) -> NvidiaResult<Option<std::sync::Arc<tenta_cache::device_ledger::Account>>> {
        match self {
            Self::Card(engine) => StepEngine::join_device_ledger(&mut **engine, p),
            Self::Stream(engine) => StepEngine::join_device_ledger(&mut **engine, p),
            Self::StreamSpan(engine) => StepEngine::join_device_ledger(&mut **engine, p),
            Self::StreamGroup(engine) => StepEngine::join_device_ledger(&mut engine.engine, p),
            Self::Nano(engine) => StepEngine::join_device_ledger(&mut **engine, p),
            Self::Dense(engine) => {
                let granule = engine.growable_granule_bytes();
                if granule == 0 {
                    return Ok(None);
                }
                let account = std::sync::Arc::new(
                    engine
                        .card()
                        .ledger()
                        .account(p, granule)
                        .map_err(|mismatch| NvidiaRefusal::NotComputed(mismatch.to_string()))?,
                );
                engine
                    .attach_ledger(&account)
                    .map_err(crate::plugin::serving::engine_failed(
                        "engine-attach-ledger",
                    ))?;
                Ok(Some(account))
            }
            // the whole-input encoder's key/value region, where it runs long inputs in passes
            Self::Encoder(engine) => {
                let granule = engine.region_granule_bytes();
                if granule == 0 {
                    return Ok(None);
                }
                let account = std::sync::Arc::new(
                    engine
                        .card()
                        .ledger()
                        .account(p, granule)
                        .map_err(|mismatch| NvidiaRefusal::NotComputed(mismatch.to_string()))?,
                );
                engine
                    .attach_ledger(&account)
                    .map_err(crate::plugin::serving::engine_failed(
                        "engine-attach-ledger",
                    ))?;
                Ok(Some(account))
            }
            _ => Ok(None),
        }
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        match self {
            Self::Whisper(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::VoxCpm2(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::Nano(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::Stream(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::StreamSpan(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::StreamGroup(engine) => StepEngine::release_slot(&mut engine.engine, slot),
            Self::Vision(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::Card(engine) => StepEngine::release_slot(&mut **engine, slot),
            Self::Group(group) => {
                group.engine.release_state_page(slot);
                Ok(())
            }
            _ => StepEngine::reset_slot(&*self, slot),
        }
    }
}

/// **What every rank of a group of `query.ranks` holds of a model of `shape`** (`get_tensor_placement`), from the
/// shape and the query alone: the query-head split (each rank its key/value head and the query heads that read
/// it), one slice, a pool block's cost to the rank in one cached layer, its weights by the residency rule, its
/// exchange and its working set at the query's seats, positions and pass. The `Err` is the reason the engine does not
/// run the group, which crosses `UNSUPPORTED`.
pub(crate) fn tensor_placement(
    shape: &ModelShapeRepr,
    query: &TensorPlacementQueryRepr,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
) -> Result<Vec<TensorPlacementRepr>, String> {
    tensor_placement_with(shape, query, card_total, compute_capability, None)
}

/// [`tensor_placement`] priced with the verify lanes the plan names (`None`: a lane a seat, at most 32).
pub(crate) fn tensor_placement_with(
    shape: &ModelShapeRepr,
    query: &TensorPlacementQueryRepr,
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
    verify_lanes: Option<u64>,
) -> Result<Vec<TensorPlacementRepr>, String> {
    if tenta_pool_runtime::layered_of(shape)
        .and_then(tenta_pool_runtime::gemma4_or_refused)
        .map_err(str::to_owned)?
        .is_some()
    {
        return Err(placement::GEMMA4_GROUP_BY_MANIFEST.to_owned());
    }
    let ranks = query.ranks as usize;
    if ranks > NVIDIA_TENSOR_MAX_RANKS {
        return Err(format!(
            "a tensor group of {ranks} ranks: this engine runs at most {NVIDIA_TENSOR_MAX_RANKS}, one key/value head a rank"
        ));
    }
    let e4m3 = group_cache_codes(query)?;
    if query.chunk_tokens > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(format!(
            "a prompt pass of {} rows: the engine's pass is at most {}",
            query.chunk_tokens,
            placement::NVIDIA_LONGEST_PROMPT_PASS
        ));
    }
    let whole: EngineShape = placement::engine_shape(shape).map_err(|e| e.to_string())?;
    if e4m3 && !crate::engine::kv_e4m3_width_served(whole.head_dim) {
        return Err(E4M3_WIDTH_REFUSED.to_owned());
    }
    let shapes = crate::tp::rank_shapes(&whole, ranks).map_err(|e| e.0)?;
    let weights = crate::tp::rank_weights_on_card(&whole, ranks).map_err(|e| e.0)?;
    // the rows the load of the whole model takes on the loading device's card (`plan_workspace`), from the same function
    let rows = placement::packed_prompt_rows(
        &whole,
        card_total,
        compute_capability,
        u64::from(query.ranks),
    );
    let limits = placement::engine_limits_rows(
        query.seats,
        query.positions,
        query.chunk_tokens,
        rows,
        verify_lanes,
    )
    .map_err(|e| e.to_string())?;
    let limits = placement::with_state_pool(limits, &whole, card_total);
    let exchange = crate::tp::exchange_bytes(&whole, &limits, ranks);
    // the load's table row holds one block more than the window needs (`plan_workspace`): a rank allocates its buffers
    // at it (the 27B's two rotary tables and its block table at 131,072 positions and 1,024 rows each cross a 2 MiB
    // granule past the window's figure, 6 MiB a rank), so the rank's own figures are priced at it
    let loaded = EngineLimits {
        max_blocks: limits.max_blocks + 1,
        ..limits
    };
    // **every rank's registered pieces, priced on every card** (a portable registration is mapped into every card of the
    // process): each rank's page-locked buffers and the embedding it keeps in host memory (the 27B's 2.5 GB a rank, four
    // ranks 31 MB of page tables a card the group priced nowhere)
    let kept = crate::tp::host_kept_embedding(&whole);
    let registered: Vec<u64> = shapes
        .iter()
        .flat_map(|rank| {
            rank.host_pinned_pieces(&loaded, 1)
                .into_iter()
                .chain(Some(kept).filter(|bytes| *bytes > 0))
        })
        .collect();
    let group_tables =
        super::runtime_overhead::registration_table_bytes(compute_capability, registered, 0);
    // Each rank is answered its own working set, priced by the shared model; the key-split prompt attention's workspace
    // is one more allocation of its pass scratch where the rank allocates it (`EngineShape::split_workspace_held`: a
    // rank that holds the one-row attention, every rank that loads, allocates none; the 27B's pair priced 830,668,800
    // bytes a card it never held)
    let working = shapes
        .iter()
        .map(|rank| {
            let mut parts = rank.working_parts(
                &loaded,
                4,
                (
                    tenta_cache::one_budget::PoolMode::Seats,
                    None,
                    crate::engine::GraphWeights::KQuant,
                ),
                false,
            );
            parts
                .pass_scratch
                .extend(Some(rank.split_workspace_held(&loaded) as u64).filter(|bytes| *bytes > 0));
            parts.tables = Some(group_tables)
                .filter(|bytes| *bytes > 0)
                .into_iter()
                .collect();
            tenta_pool_runtime::price(&parts, placement::nvidia_charge())
                .map_err(|past| past.to_string())
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(shapes
        .iter()
        .zip(weights)
        .zip(working)
        .enumerate()
        .map(
            |(rank, ((rank_shape, weight_bytes), working))| TensorPlacementRepr {
                struct_size: std::mem::size_of::<TensorPlacementRepr>(),
                rank: rank as u32,
                layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
                whole_reason: 0,
                cached_key_heads: rank_shape.kv_heads,
                key_groups: 1,
                slices: 1,
                cache_bytes_per_block: crate::engine::pool_block_bytes_of(rank_shape, e4m3),
                weight_bytes,
                exchange_bytes: exchange,
                working_allocations: working.allocations,
                working_bytes: working.bytes,
                working_budgeted: working.budgeted,
            },
        )
        .collect())
}

/// **The cache a group's ranks cut** (the plan's, ADR-0050 amendment of 2026-12-16): `true` for E4M3 keys beside E4M3
/// values (each rank's pool its own key heads' codes under the whole model's static scales, `seal_engine`), `false` for
/// f16 beside f16; any other pair is the reason the group is not run.
fn group_cache_codes(query: &TensorPlacementQueryRepr) -> Result<bool, String> {
    match (query.key_encoding, query.value_encoding) {
        (KvBlockBytesRepr::ENCODING_FP16, KvBlockBytesRepr::ENCODING_FP16) => Ok(false),
        (KvBlockBytesRepr::ENCODING_FP8_E4M3, KvBlockBytesRepr::ENCODING_FP8_E4M3) => Ok(true),
        _ => Err(
            "a tensor group's cache holds f16 keys beside f16 values, or E4M3 beside E4M3, and no other pair"
                .to_owned(),
        ),
    }
}

/// Why a group of a head width the E4M3 cache is not built for is not run under it.
const E4M3_WIDTH_REFUSED: &str = "the E4M3 cache is built for heads that are a multiple of 64 up to 256, and every width the flash attention serves where it is the attention";

/// **What every rank of a dense model's group of `query.ranks` holds** (`get_tensor_placement` of a dense shape), by the
/// residency rule over the model's `manifest` (the figures the group's seal holds its ranks to): each rank's key-head
/// share and the query heads that read it, its pool block over its own key heads, its weights as its card holds them
/// ([`crate::tp::DenseCut::rank_weights_on_card`] on a card that shares the host's memory or not, `integrated`), its
/// exchange's areas and its own shape's working set at the query's seats, positions and pass. The `Err` is the reason
/// the group is not run: a size other than 2 or 4, a cache other than an f16 or an E4M3 pair ([`group_cache_codes`]), a
/// pass past the engine's, or an attention the rule keeps whole (named), which crosses `UNSUPPORTED`. Beside them each rank's working set carries the rounding of
/// the one allocation its pools are cut from ([`crate::dense::POOL_ARENA_ROUNDING`]).
pub(crate) fn dense_tensor_placement(
    shape: &ModelShapeRepr,
    manifest: &tenta_execution_artifact::ExecutionManifest,
    query: &TensorPlacementQueryRepr,
    verify_lanes: Option<u64>,
    (card_total, compute_capability, integrated): (Option<u64>, Option<(u32, u32)>, bool),
) -> Result<Vec<TensorPlacementRepr>, String> {
    let ranks = query.ranks as usize;
    if !matches!(ranks, 2 | 4) {
        return Err(format!(
            "a tensor group of {ranks} ranks: the dense engine's group runs over 2 or 4 cards"
        ));
    }
    let e4m3 = group_cache_codes(query)?;
    if query.chunk_tokens > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(format!(
            "a prompt pass of {} rows: the engine's pass is at most {}",
            query.chunk_tokens,
            placement::NVIDIA_LONGEST_PROMPT_PASS
        ));
    }
    let whole = placement::engine_shape(shape).map_err(|e| e.to_string())?;
    if e4m3 && !crate::engine::kv_e4m3_width_served(whole.head_dim) {
        return Err(E4M3_WIDTH_REFUSED.to_owned());
    }
    let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(
        manifest,
        &crate::tp::dense_facts(&whole.dense()),
    )
    .map_err(|e| e.to_string())?;
    let rows = placement::packed_prompt_rows(
        &whole,
        card_total,
        compute_capability,
        u64::from(query.ranks),
    );
    let limits = placement::engine_limits_rows(
        query.seats,
        query.positions,
        query.chunk_tokens,
        rows,
        verify_lanes,
    )
    .map_err(|e| e.to_string())?;
    let exchange = crate::tp::dense_exchange_bytes(&whole, &limits, ranks);
    (0..ranks)
        .map(|rank| {
            let cut = crate::tp::DenseCut::of(&model, rank, ranks).map_err(|e| e.0)?;
            let (own, _) = cut.rank_shape(&whole.dense()).map_err(|e| e.0)?;
            let weight_bytes = cut
                .rank_weights_on_card(&manifest.profile.name, &manifest.tensors, integrated)
                .map_err(|e| e.0)?;
            // the rank's working set is one card's of its own shape
            let own_repr = ModelShapeRepr {
                query_heads: u64::from(own.q_heads),
                kv_heads: u64::from(own.kv_heads),
                kv_elements: u64::from(own.kv_heads * own.head_dim),
                feed_forward: u64::from(own.feed_forward),
                ..*shape
            };
            let working = placement::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::Seats,
                &own_repr,
                (query.seats, query.positions, query.chunk_tokens),
                4,
                verify_lanes,
                card_total,
                compute_capability,
                None,
                false,
            )
            .map_err(|e| e.to_string())?;
            // and the rounding of the one allocation its pools are cut from (`dense::dense_pools`)
            let pool_rounding = crate::dense::POOL_ARENA_ROUNDING;
            Ok(TensorPlacementRepr {
                struct_size: std::mem::size_of::<TensorPlacementRepr>(),
                rank: rank as u32,
                layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
                whole_reason: 0,
                cached_key_heads: own.kv_heads,
                key_groups: 1,
                slices: 1,
                cache_bytes_per_block: crate::engine::pool_block_bytes_of(
                    &EngineShape::of_dense(&own),
                    e4m3,
                ),
                weight_bytes,
                exchange_bytes: exchange,
                working_allocations: working.allocations,
                working_bytes: working.bytes + pool_rounding,
                working_budgeted: working.budgeted + pool_rounding,
            })
        })
        .collect()
}

/// **What every rank of the routed stream engine's group of `query.ranks` holds** (`get_tensor_placement` of a
/// `qwen4-exp` shape, design A of the ADR-0049 amendment of 2026-12-16), by the shared rule over the model's resident
/// `metadata` (the cut its seal reads, [`crate::stream::group::RankCut`]): each rank's key heads (one a rank on a pair),
/// its pool block over them, its weights as its card holds them ([`crate::stream::group::RankCut::weight_bytes`] over the
/// manifest's tensors), its exchange's areas and its own engine's working set, every step buffer mapped for good at the
/// widest word (`stream::stage_working_parts`), and its decode graphs (`stream::graph_parts`). The group verifies
/// nothing: no verify lane is priced.
/// The `Err` is the reason the group is not run (a size the rule does not divide, a cache other than f16, a pass past the
/// engine's), which crosses `UNSUPPORTED`.
pub(crate) fn stream_tensor_placement(
    shape: &ModelShapeRepr,
    (manifest, metadata): (
        &tenta_execution_artifact::ExecutionManifest,
        &tenta_execution_artifact::ResidentMetadata,
    ),
    query: &TensorPlacementQueryRepr,
    (card_total, compute_capability, integrated): (Option<u64>, Option<(u32, u32)>, bool),
) -> Result<Vec<TensorPlacementRepr>, String> {
    let ranks = query.ranks as usize;
    if ranks != 2 {
        return Err(format!(
            "a tensor group of {ranks} ranks: the routed stream engine's group runs over 2 cards (four cards cut its \
             attention in sequence slices, not built yet)"
        ));
    }
    let codes = query.key_encoding == KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if query.key_encoding != query.value_encoding
        || !(codes || query.key_encoding == KvBlockBytesRepr::ENCODING_FP16)
    {
        return Err(
            "the stream engine's tensor group holds f16 or E4M3 keys beside values of the same encoding and no other pair"
                .to_owned(),
        );
    }
    if query.chunk_tokens > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(format!(
            "a prompt pass of {} rows: the engine's pass is at most {}",
            query.chunk_tokens,
            placement::NVIDIA_LONGEST_PROMPT_PASS
        ));
    }
    let whole = placement::engine_shape(shape).map_err(|e| e.to_string())?;
    let mut limits = placement::working_limits(
        &whole,
        (query.seats, query.positions, query.chunk_tokens),
        Some(0),
        card_total,
        compute_capability,
    )
    .map_err(|e| e.to_string())?;
    limits.max_rows = limits.max_rows.min(crate::stream::STREAM_MAX_ROWS);
    limits.verify_lanes = 0;
    let exchange = crate::tp::stream_exchange_bytes(&whole, &limits, ranks);
    (0..ranks)
        .map(|rank| {
            let cut = crate::stream::group::RankCut::of(metadata, &whole, rank, ranks)
                .map_err(|e| e.0)?;
            let own = cut.engine_shape(&whole);
            let stream = crate::stream::StreamEngineShape::of_repr(&own, shape)
                .map_err(|e| e.0)?
                .in_group(cut.place, cut.share.shared_laid as u32)
                .with_codes(codes);
            let weight_bytes = cut.weight_bytes(&manifest.tensors).ok_or_else(|| {
                "a qwen4-exp record the stream engine's cut does not price".to_owned()
            })?;
            let mut parts = crate::stream::stage_working_parts(&stream, &limits, 4, integrated);
            parts.code.extend(
                Some(super::runtime_overhead::runtime_overhead_bytes(
                    compute_capability,
                ))
                .filter(|bytes| *bytes > 0),
            );
            // the rank's decode graphs, one a row count, as one card's (`stream::graph`)
            parts.graphs = crate::stream::graph_parts(
                &stream,
                &limits,
                compute_capability
                    .and_then(|capability| crate::engine::target_of_capability(capability).ok()),
            );
            let working = tenta_pool_runtime::price(&parts, placement::nvidia_charge())
                .map_err(|past| past.to_string())?;
            // and the rounding of the pools' and lanes' allocations: a key, a value and a lane arena a QSA layer, each to
            // the card's 2 MiB
            let pool_rounding = 3 * stream.stage_attention_layers() as u64 * (2 << 20);
            Ok(TensorPlacementRepr {
                struct_size: std::mem::size_of::<TensorPlacementRepr>(),
                rank: rank as u32,
                layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
                whole_reason: 0,
                cached_key_heads: own.kv_heads,
                key_groups: 1,
                slices: 1,
                // a layer's indexer lane (whole on every rank) beside its own key heads' rows
                cache_bytes_per_block: stream.kv_block_bytes() + stream.index_lane_bytes(),
                weight_bytes,
                exchange_bytes: exchange,
                working_allocations: working.allocations,
                working_bytes: working.bytes + pool_rounding,
                working_budgeted: working.budgeted + pool_rounding,
            })
        })
        .collect()
}

/// **Every page-locked piece a Gemma 4 group's ranks register** (each rank's [`placement::gemma4_registered_pieces`] and
/// its two stop records, `dense::DenseRank`'s `records`): a portable registration is mapped into every card of the
/// process, so each card's page tables are priced over all of them.
pub(crate) fn gemma4_group_registered(
    honest: &tenta_core_types::ModelShape,
    block: &tenta_execution_artifact::Gemma4Metadata,
    model: &tenta_tensor_parallel::residency::ShardModel,
    limits: &crate::engine::EngineLimits,
    (slices, ranks): (usize, usize),
) -> Result<Vec<u64>, String> {
    let mut registered = Vec::new();
    for rank in 0..ranks {
        let own =
            crate::tp::gemma4_group::rank_block(block, model, rank, ranks).map_err(|e| e.0)?;
        let own_shape = own.model_shape().map_err(|e| e.to_string())?;
        let engine = placement::gemma4_engine_of(&own_shape, &own).map_err(|e| e.to_string())?;
        registered.extend(
            placement::gemma4_registered_pieces(
                if slices > 1 { honest } else { &own_shape },
                &own,
                &engine,
                limits,
                None,
            )
            .ok_or_else(|| tenta_pool_runtime::LAYOUT_OF_NO_SIZE.to_owned())?,
        );
        // and the rank's two page-locked stop records (`dense::DenseRank`'s `records`)
        registered.extend([crate::tp::STOP_RECORD_BYTES as u64; 2]);
    }
    Ok(registered)
}

/// **What every rank of a Gemma 4 model's group of `query.ranks` holds** (`get_tensor_placement` of a Gemma 4 shape), by
/// the residency rule's layered cut of the model's `manifest` (`crate::tp::gemma4_group`, the figures the group's seal
/// holds its ranks to): each rank's share of the widest kind's key heads, its pool block over its own rows (its bytes a
/// block over every row it caches, a row of the model's word), its weights as its card holds them, its exchange's areas
/// and its own program's working set at the limits the model's load plans, with the rounding of the one allocation its
/// pools are cut from ([`crate::dense::POOL_ARENA_ROUNDING`]). **The layout the ranks' key heads add up to** (the host's
/// rule, `admit_tensor_placement`): shares where they sum to the shape's, `whole` (`shape-has-no-split-program`) where
/// every rank caches all of them (E2B's one key head a kind: its query heads are shared over it). The `Err` is the reason
/// the group is not run, by name: a size other than 2 or 4, a cache other than f16 or E4M3 (a rank's pool of codes priced
/// at a byte an element, as one card's), a pass past the engine's, a plan
/// naming a road the program does not take, a card of no projection build, a cut the program does not run (a layer the
/// rule keeps whole, an unaligned share, rows of other lanes), or ranks neither in shares nor whole.
pub(crate) fn gemma4_tensor_placement(
    shape: &ModelShapeRepr,
    manifest: &tenta_execution_artifact::ExecutionManifest,
    query: &TensorPlacementQueryRepr,
    (verify_lanes, plan): (Option<u64>, &[PrecisionRoleRepr]),
    (card_total, compute_capability, integrated): (Option<u64>, Option<(u32, u32)>, bool),
) -> Result<Vec<TensorPlacementRepr>, String> {
    let ranks = query.ranks as usize;
    if !matches!(ranks, 2 | 4) {
        return Err(format!(
            "a tensor group of {ranks} ranks: the dense engine's group runs over 2 or 4 cards"
        ));
    }
    let codes = query.key_encoding == KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if query.key_encoding != query.value_encoding
        || !(codes || query.key_encoding == KvBlockBytesRepr::ENCODING_FP16)
        || (codes && !placement::gemma4_codes_built(compute_capability))
    {
        return Err(placement::GEMMA4_HALF_POOL.to_owned());
    }
    if query.chunk_tokens > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(format!(
            "a prompt pass of {} rows: the engine's pass is at most {}",
            query.chunk_tokens,
            placement::NVIDIA_LONGEST_PROMPT_PASS
        ));
    }
    if let Some(why) = compute_capability
        .and_then(placement::gemma4_card_refusal)
        .or_else(|| {
            placement::gemma4_plan_refusal(plan, placement::gemma4_codes_built(compute_capability))
        })
    {
        return Err(why.to_owned());
    }
    let Some((honest, block)) =
        tenta_pool_runtime::layered_of(shape).and_then(tenta_pool_runtime::gemma4_or_refused)?
    else {
        return Err(tenta_pool_runtime::LAYOUT_OF_NO_SIZE.to_owned());
    };
    let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(
        manifest,
        &tenta_tensor_parallel::residency::ShapeFacts::of_dense(&honest),
    )
    .map_err(|e| e.to_string())?;
    let whole = placement::gemma4_engine_of(&honest, &block).map_err(|e| e.to_string())?;
    // the limits the model's load plans (`models::plan_workspace`: the whole model's engine shape)
    let limits = placement::working_limits(
        &whole,
        (query.seats, query.positions, query.chunk_tokens),
        verify_lanes,
        card_total,
        compute_capability,
    )
    .map_err(|e| e.to_string())?;
    // **a pair cut in sequence slices** (ADR-0049 amendment of 2026-12-12, E2B's and the 12B's): each rank caches every
    // key head over its slice of every table block, so a block of the group's pool costs it its row over the slices, and
    // its exchange carries its records of the other rank's heads
    let slices = tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks);
    // (the layout answered is the widest kind's cut, as AMD's: a grid where that kind is sliced, its slices the place's)
    let widest_layer = (0..block.layers.len())
        .max_by_key(|&layer| {
            let row = &block.layers[layer];
            (row.kv_heads * row.head_width, std::cmp::Reverse(layer))
        })
        .unwrap_or(0);
    let widest_slices =
        tenta_tensor_parallel::residency::layered_rank_places(&model.shape, 0, ranks)
            .ok()
            .and_then(|places| places.get(widest_layer).map(|place| place.slices))
            .unwrap_or(1);
    let exchange =
        crate::tp::gemma4_group::gemma4_exchange_bytes(&whole, &limits, &block, (slices, ranks));
    let rows_of = |shape: &tenta_core_types::ModelShape| {
        tenta_pool_runtime::KvRows::of(shape)
            .and_then(|rows| {
                rows.block_bytes(
                    u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS),
                    if codes { 1 } else { 2 },
                )
                .map(|side| (rows.rows() as u64, side))
            })
            .ok_or_else(|| "the Gemma 4 shape states no key/value rows".to_owned())
    };
    let (whole_rows, _) = rows_of(&honest)?;
    // nothing beside the shape: a rank's weights are its own figure
    let card_query = placement::NvidiaCardQuery {
        mode: tenta_cache::one_budget::PoolMode::Seats,
        seats: query.seats,
        positions: query.positions,
        chunk_tokens: query.chunk_tokens,
        state_value_bytes: placement::SEAT_RECORD_STATE_VALUE_BYTES,
        verify_lanes,
        card_total,
        compute_capability,
        streamed: None,
        integrated,
        beside: None,
    };
    // the lanes a sliced group's ranks read in tiles of its table block (the 12B's sliding lanes)
    let tiled = crate::tp::gemma4_group::tiled_lanes_of(&model, &honest, ranks).map_err(|e| e.0)?;
    // **every rank's registered pieces, priced on every card**: a portable registration is mapped into every card of the
    // process (`runtime_overhead::REGISTRATION_TABLES`), so each rank's card holds the page tables of all the group's
    // pieces, not of its own alone (four ranks of the 31B held 8 MiB a card past their own pieces' tables, a start refused
    // past its ceiling by 1.4 MB)
    let registered = gemma4_group_registered(&honest, &block, &model, &limits, (slices, ranks))?;
    let group_tables =
        super::runtime_overhead::registration_table_bytes(compute_capability, registered, 0);
    let mut answer = (0..ranks)
        .map(|rank| {
            let own = crate::tp::gemma4_group::rank_block(&block, &model, rank, ranks)
                .map_err(|e| e.0)?;
            let own_shape = own.model_shape().map_err(|e| e.to_string())?;
            // (a sliced group lays every rank's pool by its key-head group's rows, `layered_pool_shape`: the model's own
            // on a pair, the one sliced group this backend runs)
            let pooled = if slices > 1 {
                tenta_tensor_parallel::residency::layered_pool_shape(&honest, rank, ranks)
                    .map_err(|e| e.to_string())?
            } else {
                own_shape
            };
            let (own_rows, side) = rows_of(&pooled)?;
            let weight_bytes = crate::tp::DenseCut::of(&model, rank, ranks)
                .and_then(|cut| {
                    cut.rank_weights_on_card(&manifest.profile.name, &manifest.tensors, integrated)
                })
                .map_err(|e| e.0)?;
            let engine =
                placement::gemma4_engine_of(&own_shape, &own).map_err(|e| e.to_string())?;
            let parts = placement::gemma4_parts_at(
                (
                    if slices > 1 { &honest } else { &own_shape },
                    &own,
                    u32::try_from(slices).map_err(|e| e.to_string())?,
                    &tiled,
                ),
                &engine,
                &limits,
                None,
                &card_query,
            )
            .map_err(|e| e.to_string())?;
            let parts = tenta_pool_runtime::WorkingParts {
                tables: Some(group_tables)
                    .filter(|bytes| *bytes > 0)
                    .into_iter()
                    .collect(),
                ..parts
            };
            let working = tenta_pool_runtime::price(&parts, placement::nvidia_charge())
                .map_err(|past| past.to_string())?;
            // and the rounding of the one allocation its pools are cut from (`dense::dense_pools`)
            let pool_rounding = crate::dense::POOL_ARENA_ROUNDING;
            Ok(TensorPlacementRepr {
                struct_size: std::mem::size_of::<TensorPlacementRepr>(),
                rank: rank as u32,
                layout: if widest_slices > 1 {
                    TensorPlacementRepr::LAYOUT_GRID
                } else {
                    TensorPlacementRepr::LAYOUT_KEY_HEADS
                },
                whole_reason: 0,
                cached_key_heads: u32::try_from(own_shape.kv_heads).map_err(|e| e.to_string())?,
                key_groups: if widest_slices > 1 {
                    u32::try_from(ranks / widest_slices).map_err(|e| e.to_string())?
                } else {
                    1
                },
                slices: u32::try_from(widest_slices).map_err(|e| e.to_string())?,
                // the rank's bytes a block over every row it caches, a row of the model's word, over the slices
                cache_bytes_per_block: (2 * side * own_rows)
                    .div_ceil(whole_rows.max(1))
                    .div_ceil(slices as u64),
                weight_bytes,
                exchange_bytes: exchange,
                working_allocations: working.allocations,
                working_bytes: working.bytes + pool_rounding,
                working_budgeted: working.budgeted + pool_rounding,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    // (a sliced group's key-head groups each hold their heads over their slices)
    let cached: u64 = answer
        .iter()
        .map(|rank| u64::from(rank.cached_key_heads))
        .sum::<u64>()
        / widest_slices as u64;
    if cached != shape.kv_heads {
        if !answer
            .iter()
            .all(|rank| u64::from(rank.cached_key_heads) == shape.kv_heads)
        {
            return Err(format!(
                "a Gemma 4 group of {ranks} caches {cached} key heads of the widest kind over its ranks, neither the \
                 shape's {} in shares nor all of them on every rank",
                shape.kv_heads
            ));
        }
        for rank in &mut answer {
            rank.layout = TensorPlacementRepr::LAYOUT_WHOLE;
            rank.whole_reason = TensorPlacementRepr::WHOLE_SHAPE;
        }
    }
    Ok(answer)
}

/// **What every rank of a Muse Glimmer model's group of `query.ranks` holds** (`get_tensor_placement` of a Muse Glimmer
/// shape, ADR-0049 amendment of 2026-12-19), by the residency rule's layered cut of the model's `manifest`
/// (`crate::tp::muse_glimmer_group`, the figures the group's seal holds its ranks to): on two cards each rank's one key
/// head of the two (`LAYOUT_KEY_HEADS`), on four the grid of two key-head groups by two sequence slices (`LAYOUT_GRID`,
/// each rank its group's one key head over every other block of the table); each rank's pool block over its own rows
/// (`residency::layered_pool_shape`, a row of its key-head group's, over its slices), its weights as its card holds them, its
/// exchange's areas (a grid's a row's slice records of its pair peer's heads beside a partial row) and its own program's
/// working set at the limits the model's load plans (a grid rank's record arrays among its step buffers), every rank's
/// registered pieces priced on every card, with the rounding of the one allocation its pools are cut from
/// ([`crate::dense::POOL_ARENA_ROUNDING`]). The `Err` is the reason the group is not run, by name: an unsupported exchange, a grid of more than two slices a key-head group, a cache other than f16, a pass past the engine's, a card of no
/// target, a plan naming a road the program does not take, or a cut the rule refuses.
///
/// **On the grid a rank lays its slice's data.** A sliced group's pool is laid by its key-head group's rows
/// (`layered_pool_shape`: its group's one key head of 128, a row of 128), one rank block of sixteen positions a table
/// block of 32, so a rank lays 8,192 bytes a table block a layer (4,096 a host block of sixteen positions), its slice's
/// sixteen positions of its group's one key head.
pub(crate) fn muse_glimmer_tensor_placement(
    shape: &ModelShapeRepr,
    manifest: &tenta_execution_artifact::ExecutionManifest,
    query: &TensorPlacementQueryRepr,
    (verify_lanes, plan): (Option<u64>, &[PrecisionRoleRepr]),
    (card_total, compute_capability, integrated): (Option<u64>, Option<(u32, u32)>, bool),
) -> Result<Vec<TensorPlacementRepr>, String> {
    let ranks = query.ranks as usize;
    crate::tp::admit_ranks(ranks).map_err(|e| e.0)?;
    if query.key_encoding != KvBlockBytesRepr::ENCODING_FP16
        || query.value_encoding != KvBlockBytesRepr::ENCODING_FP16
    {
        return Err(placement::MUSE_GLIMMER_HALF_POOL.to_owned());
    }
    if query.chunk_tokens > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(format!(
            "a prompt pass of {} rows: the engine's pass is at most {}",
            query.chunk_tokens,
            placement::NVIDIA_LONGEST_PROMPT_PASS
        ));
    }
    if let Some(why) = compute_capability
        .and_then(placement::muse_glimmer_card_refusal)
        .or_else(|| placement::muse_glimmer_plan_refusal(plan))
    {
        return Err(why.to_owned());
    }
    let Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer {
        shape: honest,
        block,
    })) = tenta_pool_runtime::layered_of(shape)
    else {
        return Err(tenta_pool_runtime::LAYOUT_OF_NO_SIZE.to_owned());
    };
    let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(
        manifest,
        &tenta_tensor_parallel::residency::ShapeFacts::of_dense(&honest),
    )
    .map_err(|e| e.to_string())?;
    let slices = tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks);
    let whole = placement::muse_glimmer_engine_of(&honest, &block).map_err(|e| e.to_string())?;
    // the limits the model's load plans (`models::plan_workspace`: the whole model's engine shape)
    let limits = placement::working_limits(
        &whole,
        (query.seats, query.positions, query.chunk_tokens),
        verify_lanes,
        card_total,
        compute_capability,
    )
    .map_err(|e| e.to_string())?;
    let exchange = crate::tp::muse_glimmer_group::muse_glimmer_exchange_bytes(
        &whole, &limits, &block, ranks, &model,
    )
    .map_err(|e| e.0)?;
    let rows_of = |shape: &tenta_core_types::ModelShape| {
        tenta_pool_runtime::KvRows::of(shape)
            .and_then(|rows| {
                rows.block_bytes(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS), 2)
                    .map(|side| (rows.rows() as u64, side))
            })
            .ok_or_else(|| "the Muse Glimmer shape states no key/value rows".to_owned())
    };
    let (whole_rows, _) = rows_of(&honest)?;
    // nothing beside the shape: a rank's weights are its own figure
    let card_query = placement::NvidiaCardQuery {
        mode: tenta_cache::one_budget::PoolMode::Seats,
        seats: query.seats,
        positions: query.positions,
        chunk_tokens: query.chunk_tokens,
        state_value_bytes: placement::SEAT_RECORD_STATE_VALUE_BYTES,
        verify_lanes,
        card_total,
        compute_capability,
        streamed: None,
        integrated,
        beside: None,
    };
    // each rank's pool shape, share and engine shape
    let ranked = (0..ranks)
        .map(|rank| {
            let own = tenta_tensor_parallel::residency::layered_pool_shape(&honest, rank, ranks)
                .map_err(|e| e.to_string())?;
            let share = crate::dense::muse_glimmer::MuseGlimmerShare::of(&block, ranks, rank)
                .map_err(|e| e.0)?;
            let engine = placement::muse_glimmer_rank_engine(&own, &block, &share)
                .map_err(|e| e.to_string())?;
            Ok((own, share, engine))
        })
        .collect::<Result<Vec<_>, String>>()?;
    // **every rank's registered pieces, priced on every card** (a portable registration is mapped into every card of the
    // process, as a Gemma 4 group's, [`gemma4_group_registered`]), and each rank's two stop records
    let registered = ranked
        .iter()
        .flat_map(|(own, _, engine)| {
            placement::muse_glimmer_registered_pieces(own, &block, engine, &limits)
                .into_iter()
                .chain([crate::tp::STOP_RECORD_BYTES as u64; 2])
        })
        .collect::<Vec<_>>();
    let group_tables =
        super::runtime_overhead::registration_table_bytes(compute_capability, registered, 0);
    let answer = ranked
        .iter()
        .enumerate()
        .map(|(rank, (own, share, engine))| {
            let (own_rows, side) = rows_of(own)?;
            let weight_bytes = crate::tp::DenseCut::of(&model, rank, ranks)
                .and_then(|cut| {
                    cut.rank_weights_on_card(&manifest.profile.name, &manifest.tensors, integrated)
                })
                .map_err(|e| e.0)?;
            let parts = placement::muse_glimmer_parts_at(
                (own, &block, share),
                engine,
                &limits,
                &card_query,
            )
            .map_err(|e| e.to_string())?;
            let parts = tenta_pool_runtime::WorkingParts {
                tables: Some(group_tables)
                    .filter(|bytes| *bytes > 0)
                    .into_iter()
                    .collect(),
                ..parts
            };
            let working = tenta_pool_runtime::price(&parts, placement::nvidia_charge())
                .map_err(|past| past.to_string())?;
            // and the rounding of the one allocation its pools are cut from (`dense::layered_pools`)
            let pool_rounding = crate::dense::POOL_ARENA_ROUNDING;
            Ok(TensorPlacementRepr {
                struct_size: std::mem::size_of::<TensorPlacementRepr>(),
                rank: rank as u32,
                layout: if slices > 1 {
                    TensorPlacementRepr::LAYOUT_GRID
                } else {
                    TensorPlacementRepr::LAYOUT_KEY_HEADS
                },
                whole_reason: 0,
                cached_key_heads: share.kv_heads(),
                // (a key-head split is one key-head group, as the host reads its layout)
                key_groups: if slices > 1 {
                    u32::try_from(ranks / slices).map_err(|e| e.to_string())?
                } else {
                    1
                },
                slices: u32::try_from(slices).map_err(|e| e.to_string())?,
                // the rank's bytes a block over every row it caches, a row of the model's word, over its slices (its
                // key-head group's rows where the group is sliced, `layered_pool_shape`)
                cache_bytes_per_block: (2 * side * own_rows)
                    .div_ceil(whole_rows.max(1))
                    .div_ceil(slices as u64),
                weight_bytes,
                exchange_bytes: exchange,
                working_allocations: working.allocations,
                working_bytes: working.bytes + pool_rounding,
                working_budgeted: working.budgeted + pool_rounding,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    // (a grid's key-head groups each hold their heads over their slices)
    let cached: u64 = answer
        .iter()
        .map(|rank| u64::from(rank.cached_key_heads))
        .sum::<u64>()
        / slices as u64;
    if cached != shape.kv_heads {
        return Err(format!(
            "a Muse Glimmer group of {ranks} caches {cached} key heads over its ranks, not the shape's {}",
            shape.kv_heads
        ));
    }
    Ok(answer)
}

/// The working set's record as group 18 answers one card's (for the tests' comparison with a rank's).
#[cfg(test)]
fn one_card_working(
    shape: &ModelShapeRepr,
    query: &TensorPlacementQueryRepr,
) -> tenta_device::plugin::repr::WorkingSetRepr {
    placement::working_set(
        shape,
        query.seats,
        query.positions,
        query.chunk_tokens,
        None,
        None,
        false,
    )
    .unwrap()
}

// ---- the C words ---------------------------------------------------------------------------------

fn finish_unit(result: NvidiaResult<()>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.cross(),
    }
}

/// Says a refusal by name on the process's error stream, as the AMD backend does, and passes it on.
fn named<T>(word: &str, result: NvidiaResult<T>) -> NvidiaResult<T> {
    if let Err(refusal) = &result {
        eprintln!("tenta-backend-nvidia {word} refused: {refusal}");
    }
    result
}

/// `span_model` (group 23): the routed stream engine's load split by layers over the stages' cards
/// ([`crate::stream::span::NvidiaStreamSpan`]), or NemoChonk Nano's ([`crate::nano_arena::NanoSpan`]); every other model is
/// refused by name at the load's record.
extern "C" fn span_model(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    stages: SliceRepr<DeviceStageRepr>,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        let Ok(stages) = core_ffi::with_slice_bounded(
            GroupFunction::SpanModel,
            stages,
            tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_device_span(&stages).is_err() {
            return Status::INVALID;
        }
        finish_unit(named(
            "span_model",
            (|| {
                let devices = {
                    let backend = executor::backend();
                    stages
                        .iter()
                        .map(|stage| {
                            backend
                                .model_device(stage.device, GroupFunction::SpanModel)
                                .map(|device| (device, stage.layer_end))
                        })
                        .collect::<NvidiaResult<Vec<(ModelDevice, u32)>>>()?
                };
                let mut state = models();
                let dev = state.device_of_load(load)?;
                state.span_model(&dev, load, &context, &devices)
            })(),
        ))
    })
}

/// **The stages of a span by layers, admitted** (group 23): stage zero on the card the load began on, every stage's
/// device opened under the load's envelope, one compute capability, no card twice.
///
/// # Errors
/// A stage that breaks one of those, by name.
pub(crate) fn admit_stages(
    loading: &ModelDevice,
    stages: &[(ModelDevice, u32)],
) -> NvidiaResult<Vec<(Arc<Card>, u32)>> {
    let Some((first, _)) = stages.first() else {
        return Err(refused("a span of no stage".to_owned()));
    };
    if !Arc::ptr_eq(&first.card, &loading.card) {
        return Err(refused(
            "stage zero is not the card the load was begun on".to_owned(),
        ));
    }
    let capability = first.card.info().compute_capability;
    for (index, (stage, _)) in stages.iter().enumerate() {
        if stage.security != loading.security {
            return Err(refused(format!(
                "stage {index}'s device was opened under another envelope than the load"
            )));
        }
        if stage.card.info().compute_capability != capability {
            return Err(refused(format!(
                "stage {index} is compute capability {:?} and stage zero {capability:?}: one target a span",
                stage.card.info().compute_capability
            )));
        }
        if stages[..index]
            .iter()
            .any(|(earlier, _)| Arc::ptr_eq(&earlier.card, &stage.card))
        {
            return Err(refused(format!(
                "stage {index} names a card an earlier stage runs"
            )));
        }
    }
    Ok(stages
        .iter()
        .map(|(stage, end)| (Arc::clone(&stage.card), *end))
        .collect())
}

/// **A span by layers, sealed** (group 23): every stage of the routed stream engine cut for its range of layers on its
/// card, outside the one budget, and filled from the load's host arena; the stages joined by their hand-off inboxes.
///
/// # Errors
/// A model the stream engine does not run, ranges that do not cover the model, or a driver refusal.
pub(crate) fn seal_stream_span<A: NvidiaArena>(
    stages: &[(Arc<Card>, u32)],
    sealed: &NvidiaSealedModel<A>,
    (limits, kv_e4m3): (EngineLimits, bool),
    state_format: crate::emitter::kernels::recurrence::StateFormat,
) -> NvidiaResult<NvidiaResidentEngine> {
    let not_computed = |error: EngineError| NvidiaRefusal::NotComputed(error.0);
    if sealed.profile.name != crate::plugin::model_load::NVIDIA_STREAM_PROFILE {
        return Err(NvidiaRefusal::NotComputed(
            "a span by layers is built for the routed stream engine (qwen4-exp)".to_owned(),
        ));
    }
    let mut weights = ResidentWeights::of(sealed);
    let mut engines = Vec::with_capacity(stages.len());
    let mut start = 0_usize;
    for (card, end) in stages {
        let end = *end as usize;
        let cut = crate::stream::NvidiaStreamEngine::cut(
            card,
            &sealed.metadata,
            &sealed.shape,
            limits,
            state_format,
            (false, kv_e4m3),
            Some(start..end),
            None,
        )
        .map_err(not_computed)?;
        let pull = WholePull::Stream;
        engines.push(
            cut.filled_with(&mut |name, wanted| pull.read(&mut weights, name, wanted))
                .map_err(not_computed)?,
        );
        start = end;
    }
    crate::stream::span::NvidiaStreamSpan::new(engines)
        .map(|span| NvidiaResidentEngine::StreamSpan(Box::new(span)))
        .map_err(not_computed)
}

/// `get_stage_ledger` (group 23): the ledger of a group's rank on the host's card `stage`; stage zero of a one-card
/// model is its ledger.
extern "C" fn get_stage_ledger(
    seat: *const SeatContextRepr,
    stage: u32,
    out: *mut PlacementLedgerRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answered = (|| -> NvidiaResult<PlacementLedgerRepr> {
            executor::backend().admit_function(GroupFunction::GetStageLedger)?;
            // The ledger inputs are read with the cell, under the map lock; their refusal is answered where it was.
            let (rank, group, inputs, dev) = crate::plugin::models::on_served(
                GroupFunction::GetStageLedger,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    let served = state.served(&dev, &seat, GroupFunction::GetStageLedger)?;
                    let inputs = state.ledger_inputs(&dev, &seat);
                    Ok((served, (inputs, dev)))
                },
                |served, (inputs, dev)| {
                    let rank = served.engine().rank_ledger(stage)?;
                    let group = matches!(served.engine(), NvidiaResidentEngine::Group(_));
                    Ok((rank, group, inputs, dev))
                },
            )?;
            if let Some(ledger) = rank {
                return Ok(ledger);
            }
            if group || stage != 0 {
                return Err(NvidiaRefusal::OutOfRange);
            }
            let (shape, limits, weights, kv_e4m3, tower, state_bytes) = inputs?;
            let report = placement::report(&crate::plugin::card::CardFacts::of_card(&dev.card))?;
            if tower {
                return crate::plugin::seats::tower_placement_ledger(
                    &shape,
                    &limits,
                    weights,
                    report.device_total,
                    report.device_free,
                );
            }
            crate::plugin::seats::placement_ledger_in(
                &shape,
                &limits,
                weights,
                report.device_total,
                report.device_free,
                kv_e4m3,
                state_bytes,
            )
        })();
        match answered {
            Ok(value) if ffi::write_out(out, value) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.cross(),
        }
    })
}

/// `span_tensor` (group 25): the load's ranks, admitted whole, each device resolved before the load is touched.
extern "C" fn span_tensor(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    ranks: SliceRepr<TensorRankRepr>,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        let Ok(ranks) = core_ffi::with_slice_bounded(
            GroupFunction::SpanTensor,
            ranks,
            TENSOR_SPAN_MAX_RANKS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_tensor_span(&ranks).is_err() {
            return Status::INVALID;
        }
        finish_unit(named(
            "span_tensor",
            (|| {
                if ranks.iter().any(|rank| rank.pool_bytes != 0) {
                    return Err(refused(
                        "a byte budget of its own for a rank: every rank's pool is cut by the policy's"
                            .to_owned(),
                    ));
                }
                let devices = {
                    let backend = executor::backend();
                    ranks
                        .iter()
                        .map(|rank| backend.model_device(rank.device, GroupFunction::SpanTensor))
                        .collect::<NvidiaResult<Vec<ModelDevice>>>()?
                };
                let mut state = models();
                let dev = state.device_of_load(load)?;
                state.span_tensor(&dev, load, &context, &devices)
            })(),
        ))
    })
}

/// **A tensor group's placement under a compute-precision plan** (group 24): the plan resolved as `set_precision_plan`
/// resolves it, a recurrent state other than exact refused by name (a group's ranks compute the state in `f32`), and the
/// group priced as the native path with the engine's own prompt pass, which no plan changes.
pub(crate) fn tensor_placement_planned(
    shape: &ModelShapeRepr,
    query: &TensorPlacementQueryRepr,
    plan: &[PrecisionRoleRepr],
    card_total: Option<u64>,
    compute_capability: Option<(u32, u32)>,
) -> Result<Vec<TensorPlacementRepr>, String> {
    let (state, _) = crate::plugin::precision::resolve(
        plan,
        false,
        crate::plugin::precision::ActivationChoice::Priced,
    )?;
    // the default state of a group is f32; only a written lower one is refused
    if state != crate::emitter::kernels::recurrence::StateFormat::F32
        && crate::plugin::precision::state_written(plan)
    {
        return Err(
            "a tensor group keeps the recurrent state exact (its ranks compute the state in f32)"
                .to_owned(),
        );
    }
    tensor_placement_with(
        shape,
        &TensorPlacementQueryRepr {
            chunk_tokens: placement::NVIDIA_PROMPT_PASS,
            ..*query
        },
        card_total,
        compute_capability,
        crate::plugin::precision::verify_lanes(plan),
    )
}

/// `get_tensor_placement` (group 25): every rank's placement of a group, before any load, into the caller's
/// destination, and their count. A plan is resolved as `set_precision_plan` resolves it (a refused plan or a
/// recurrent state other than exact is `UNSUPPORTED`, by name), as is a group the engine does not run. The resident
/// metadata beside the manifest (ABI 83) is held to its address and the manifest's section as the working-set words
/// hold it, and otherwise unread: this backend's ranks are its manifest's cut.
#[allow(clippy::too_many_arguments)]
extern "C" fn get_tensor_placement(
    device: tenta_device::plugin::repr::DeviceHandle,
    shape: *const ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    query: *const TensorPlacementQueryRepr,
    plan: SliceRepr<PrecisionRoleRepr>,
    out: MutSliceRepr<TensorPlacementRepr>,
    written: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::GetTensorPlacement;
        let (Some(shape), Some(query), Some(artifact), Some(resident)) = (
            ffi::read_in(shape),
            ffi::read_in(query),
            ffi::read_in(manifest),
            ffi::read_in(metadata),
        ) else {
            return Status::INVALID;
        };
        let Ok(Some((bytes, named))) =
            core_ffi::read_working_set_artifacts(function, &artifact, &resident)
        else {
            return Status::INVALID;
        };
        if named.as_ref().is_some_and(|(metadata, address)| {
            tenta_execution_artifact::metadata_named_by(bytes, (metadata, address)).is_err()
        }) {
            return Status::INVALID;
        }
        let planned = plan.len != 0;
        let nano = crate::plugin::nano::is_nano(&shape);
        if bytes.is_empty()
            || !nano && shape.admit_for(function).is_err()
            || query.admit(planned).is_err()
            || !ffi::can_write(written)
        {
            return Status::INVALID;
        }
        let (card_total, capability, integrated) =
            match executor::backend().model_device(device, function) {
                Ok(model_device) => (
                    Some(model_device.card.info().total_memory),
                    Some(model_device.card.info().compute_capability),
                    model_device.card.info().integrated,
                ),
                Err(refusal) => return refusal.cross(),
            };
        // a dense model's ranks are the residency rule's cut of its manifest, a Gemma 4 or Muse Glimmer model's its
        // layered cut
        let gemma4 = tenta_pool_runtime::layered_of(&shape)
            .and_then(tenta_pool_runtime::gemma4_or_refused)
            .is_ok_and(|gemma| gemma.is_some());
        let muse_glimmer = matches!(
            tenta_pool_runtime::layered_of(&shape),
            Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { .. }))
        );
        let dense = !gemma4
            && !muse_glimmer
            && placement::engine_shape(&shape).is_ok_and(|engine| engine.is_dense());
        let routed_stream = shape.stream.stream_present != 0;
        let answered = if nano {
            let roles = if planned {
                match core_ffi::with_slice_bounded(
                    function,
                    plan,
                    tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
                    |borrowed| Ok(borrowed.to_vec()),
                ) {
                    Ok(roles) => roles,
                    Err(_) => return Status::INVALID,
                }
            } else {
                Vec::new()
            };
            tenta_execution_artifact::ExecutionManifest::decode(bytes)
                .map_err(|error| format!("the manifest: {error}"))
                .and_then(|manifest| {
                    crate::plugin::nano::tensor_placement(&manifest, &query, &roles, capability)
                        .map_err(|error| error.to_string())
                })
        } else if routed_stream {
            // the routed stream's ranks are the shared rule's cut of its resident metadata (ABI 83), which it is priced
            // beside or refused without
            let roles = if planned {
                match core_ffi::with_slice_bounded(
                    function,
                    plan,
                    tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
                    |borrowed| Ok(borrowed.to_vec()),
                ) {
                    Ok(roles) => roles,
                    Err(_) => return Status::INVALID,
                }
            } else {
                Vec::new()
            };
            tenta_execution_artifact::ExecutionManifest::decode(bytes)
                .map_err(|error| format!("the manifest: {error}"))
                .and_then(|manifest| {
                    let (metadata, _) = named.ok_or_else(|| {
                        "the routed stream engine's group is priced beside its resident metadata, and none was passed"
                            .to_owned()
                    })?;
                    let metadata =
                        tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                            .map_err(|error| format!("the resident metadata: {error}"))?;
                    if planned {
                        let (state, _) = crate::plugin::precision::resolve(
                            &roles,
                            false,
                            crate::plugin::precision::ActivationChoice::Priced,
                        )?;
                        if state != crate::emitter::kernels::recurrence::StateFormat::F32
                            && crate::plugin::precision::state_written(&roles)
                        {
                            return Err("a tensor group keeps the recurrent state exact (its ranks compute the state in f32)".to_owned());
                        }
                    }
                    let query = TensorPlacementQueryRepr {
                        chunk_tokens: if planned {
                            crate::plugin::precision::prompt_pass(&roles)
                        } else {
                            query.chunk_tokens
                        },
                        ..query
                    };
                    stream_tensor_placement(
                        &shape,
                        (&manifest, &metadata),
                        &query,
                        (card_total, capability, integrated),
                    )
                })
        } else if gemma4 || muse_glimmer || dense {
            let roles = if planned {
                match core_ffi::with_slice_bounded(
                    function,
                    plan,
                    tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
                    |borrowed| Ok(borrowed.to_vec()),
                ) {
                    Ok(roles) => roles,
                    Err(_) => return Status::INVALID,
                }
            } else {
                Vec::new()
            };
            tenta_execution_artifact::ExecutionManifest::decode(bytes)
                .map_err(|error| format!("the manifest: {error}"))
                .and_then(|manifest| {
                    // beside a plan the host names no pass: the working set is sized for the plan's
                    let query = TensorPlacementQueryRepr {
                        chunk_tokens: if planned {
                            crate::plugin::precision::prompt_pass(&roles)
                        } else {
                            query.chunk_tokens
                        },
                        ..query
                    };
                    let verify_lanes = crate::plugin::precision::verify_lanes(&roles);
                    if gemma4 {
                        return gemma4_tensor_placement(
                            &shape,
                            &manifest,
                            &query,
                            (verify_lanes, &roles),
                            (card_total, capability, integrated),
                        );
                    }
                    if muse_glimmer {
                        return muse_glimmer_tensor_placement(
                            &shape,
                            &manifest,
                            &query,
                            (verify_lanes, &roles),
                            (card_total, capability, integrated),
                        );
                    }
                    dense_tensor_placement(
                        &shape,
                        &manifest,
                        &query,
                        verify_lanes,
                        (card_total, capability, integrated),
                    )
                })
        } else if planned {
            let roles = core_ffi::with_slice_bounded(
                function,
                plan,
                tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
                |borrowed| Ok(borrowed.to_vec()),
            );
            match roles {
                Ok(roles) => {
                    tensor_placement_planned(&shape, &query, &roles, card_total, capability)
                }
                Err(_) => return Status::INVALID,
            }
        } else {
            tensor_placement(&shape, &query, card_total, capability)
        };
        let answered = match answered {
            Ok(answered) => answered,
            Err(why) => {
                // a host that weighs its plans asks for the same group many times over
                static SAID: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
                let mut said = SAID
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *said != why {
                    eprintln!("tenta-backend-nvidia tensor placement refused: {why}");
                    *said = why;
                }
                return Status::UNSUPPORTED;
            }
        };
        ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..answered.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&answered);
            if ffi::write_out(written, answered.len() as u64) {
                Status::OK
            } else {
                Status::INVALID
            }
        })
        .unwrap_or(Status::INVALID)
    })
}

/// `get_tensor_links` (group 25): the links the seal measured, into the caller's destination, and their count.
extern "C" fn get_tensor_links(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<TensorLinkRepr>,
    written: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let links = (|| -> NvidiaResult<Vec<TensorLinkRepr>> {
            executor::backend().admit_function(GroupFunction::GetTensorLinks)?;
            crate::plugin::models::on_served(
                GroupFunction::GetTensorLinks,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    Ok((
                        state.served(&dev, &seat, GroupFunction::GetTensorLinks)?,
                        (),
                    ))
                },
                |served, ()| Ok(served.engine().links().to_vec()),
            )
        })();
        let links = match links {
            Ok(links) => links,
            Err(refusal) => return refusal.cross(),
        };
        ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..links.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&links);
            if ffi::write_out(written, links.len() as u64) {
                Status::OK
            } else {
                Status::INVALID
            }
        })
        .unwrap_or(Status::INVALID)
    })
}

/// The device-span group (ABI 21 group 23): its ledger word answers each rank, its layer span and its stages' working
/// sets answer the `qwen4-exp` stream.
pub(crate) fn device_span_table() -> DeviceSpanApi {
    DeviceSpanApi {
        struct_size: std::mem::size_of::<DeviceSpanApi>(),
        span_model: Some(span_model),
        get_stage_ledger: Some(get_stage_ledger),
        // ABI 56 `stage-working-set`: a span's stages priced one by one (the qwen4-exp stream's alone)
        plan_stage_working_set: Some(crate::plugin::model_tables::plan_stage_working_set),
    }
}

/// The tensor-span group, complete (ABI 23 group 25).
pub(crate) fn tensor_span_table() -> TensorSpanApi {
    TensorSpanApi {
        struct_size: std::mem::size_of::<TensorSpanApi>(),
        span_tensor: Some(span_tensor),
        get_tensor_placement: Some(get_tensor_placement),
        get_tensor_links: Some(get_tensor_links),
    }
}

/// **The encoder shape a model of resident profile `profile` is sealed with**: its layers' attention (a Gemma model's two
/// kinds, by its layers' records), its rotary tables, its additions, its pass of a seat's row of `max_blocks` blocks at
/// most `ENCODER_MAX_KEYS`, and its longest input: the whole row where the shape runs long inputs in passes under the
/// half-precision `attention` ([`crate::encoder::EncoderShape::passes_long_inputs`]), else the pass (the one shape the seal
/// builds the encoder of and the host prices it by).
///
/// # Errors
/// A shape the encoder cannot read.
pub(crate) fn encoder_shape_of(
    profile: &str,
    shape: &crate::engine::EngineShape,
    metadata: &tenta_execution_artifact::ResidentMetadata,
    max_blocks: usize,
    attention: crate::encoder::EncoderAttention,
) -> NvidiaResult<crate::encoder::EncoderShape> {
    if metadata.attention_kinds.is_empty() && shape.rotary_dim != shape.head_dim as usize {
        return Err(NvidiaRefusal::NotComputed(
            "the encoder rotates whole heads".to_owned(),
        ));
    }
    let name = profile;
    let llama = name == "amd-llama-bidirectional";
    let kinds = &metadata.attention_kinds;
    let (geometry, ropes, gemma) = if kinds.is_empty() {
        (
            vec![
                crate::encoder::LayerGeometry {
                    q_heads: shape.q_heads,
                    kv_heads: shape.kv_heads,
                    head_dim: shape.head_dim,
                    radius: crate::emitter::kernels::encoder_attention::NO_RADIUS,
                    rope: 0,
                    scale: 1.0 / (shape.head_dim as f32).sqrt(),
                };
                shape.layers
            ],
            vec![crate::encoder::RopeKind {
                base: shape.rope_base,
            }],
            None,
        )
    } else {
        // a Gemma model's two attention kinds, each layer's named by its manifest record
        let mut geometry = Vec::with_capacity(shape.layers);
        for layer in &metadata.layers {
            let index = kinds
                .iter()
                .position(|kind| kind.layer_kind == layer.layer_kind)
                .ok_or_else(|| {
                    NvidiaRefusal::NotComputed("a layer of an undeclared attention kind".to_owned())
                })?;
            let kind = &kinds[index];
            geometry.push(crate::encoder::LayerGeometry {
                q_heads: kind.query_heads,
                kv_heads: kind.kv_heads,
                head_dim: kind.head_dim,
                radius: if kind.window_radius == 0 {
                    crate::emitter::kernels::encoder_attention::NO_RADIUS
                } else {
                    kind.window_radius
                },
                rope: index,
                scale: f32::from_bits(kind.score_scale_bits),
            });
        }
        (
            geometry,
            kinds
                .iter()
                .map(|kind| crate::encoder::RopeKind {
                    base: f32::from_bits(kind.rope_base_bits),
                })
                .collect(),
            Some(crate::encoder::GemmaSpec {
                embedding_scale: f32::from_bits(metadata.embedding_scale_bits),
                per_layer_input: metadata.per_layer_input,
            }),
        )
    };
    let row = (max_blocks as u32).saturating_mul(crate::engine::CUDA_POOL_BLOCK_POSITIONS);
    let pass = row.min(crate::emitter::kernels::encoder_attention::ENCODER_MAX_KEYS);
    let mut encoder = crate::encoder::EncoderShape {
        layers: shape.layers,
        hidden: shape.hidden,
        feed_forward: shape.feed_forward,
        eps: shape.eps,
        vocabulary: shape.vocabulary,
        max_rows: pass,
        max_positions: pass,
        bidirectional: llama || gemma.is_some(),
        head_norms: !llama,
        adjacent_rotary: llama,
        rope_divisors: metadata
            .sources
            .iter()
            .any(|source| source.name == "rope_freqs.weight"),
        tied_head: name == "amd-qwen3-dense",
        geometry,
        ropes,
        gemma,
    };
    if row > pass
        && attention == crate::encoder::EncoderAttention::Half
        && encoder.passes_long_inputs()
    {
        encoder.max_positions = row;
    }
    Ok(encoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A group's ranks are placed so the nearest cards meet at the exchange's first step, rank zero kept**: on the
    /// 3090 host's four cards of a group (card 2 alone on its host bridge, cards 3 and 4 on one, card 5 alone: NVML's 30
    /// within a bridge, 40 across) the order is 0, 3, 1, 2 (cards 2, 5, 3, 4: 2 with 5 and 3 with 4 at the first step);
    /// with the bridged pair already at the first step the host's order stays; a second-step tie keeps the earlier
    /// order; levels all alike, unknown, of another size, a pair and a group of three keep the host's order; rank zero
    /// never moves. **Mutation caught:** the second step weighed before the first (0, 1, 3, 2 on this host's cards).
    #[test]
    fn a_groups_ranks_meet_their_nearest_cards_at_the_first_step() {
        let levels = |pairs: &[((usize, usize), u32)], ranks: usize, default: u32| {
            let mut levels = vec![vec![default; ranks]; ranks];
            for (rank, row) in levels.iter_mut().enumerate() {
                row[rank] = 0;
            }
            for &((a, b), level) in pairs {
                levels[a][b] = level;
                levels[b][a] = level;
            }
            levels
        };
        // cards 2, 3, 4, 5: 3 and 4 behind one host bridge
        let host = levels(&[((1, 2), 30)], 4, 40);
        assert_eq!(rank_order(4, Some(&host)), [0, 3, 1, 2]);
        // the bridged pair already meets at the first step
        let paired = levels(&[((2, 3), 30)], 4, 40);
        assert_eq!(rank_order(4, Some(&paired)), [0, 1, 2, 3]);
        // two bridged pairs, one with rank zero: both at the first step, the second step's tie keeps the earlier order
        let two = levels(&[((0, 2), 30), ((1, 3), 30)], 4, 40);
        assert_eq!(rank_order(4, Some(&two)), [0, 2, 1, 3]);
        // the nearest pairs (one switch, then several) take the first step
        let switch = levels(&[((0, 3), 10), ((1, 2), 20), ((0, 1), 30)], 4, 50);
        assert_eq!(rank_order(4, Some(&switch)), [0, 3, 1, 2]);
        for alike in [levels(&[], 4, 40), levels(&[], 4, 0)] {
            assert_eq!(
                rank_order(4, Some(&alike)),
                [0, 1, 2, 3],
                "a tie keeps the host's order"
            );
        }
        assert_eq!(rank_order(4, None), [0, 1, 2, 3], "no levels");
        assert_eq!(
            rank_order(4, Some(&levels(&[], 2, 40))),
            [0, 1, 2, 3],
            "levels of another size"
        );
        assert_eq!(rank_order(2, Some(&levels(&[], 2, 40))), [0, 1], "a pair");
        assert_eq!(
            rank_order(3, Some(&levels(&[((1, 2), 30)], 3, 40))),
            [0, 1, 2],
            "a group of three"
        );
        // eight ranks: every order keeps rank zero first and is a permutation
        let eight = levels(&[((0, 5), 10), ((2, 7), 10), ((1, 4), 20)], 8, 40);
        let order = rank_order(8, Some(&eight));
        assert_eq!(order[0], 0);
        assert_eq!(
            order[1], 5,
            "rank zero's nearest card is its first-step peer"
        );
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
    }

    /// The hybrid engine's group refuses K-quant weights by name, naming its engine; the dense engine's group cuts them.
    #[test]
    fn a_hybrid_tensor_group_refuses_k_quant_weights_by_name_and_the_dense_group_cuts_them() {
        let why = admit_weights(true, false).expect_err("K-quant weights are refused");
        assert!(why.to_string().contains("K-quant"), "{why}");
        assert!(why.to_string().contains("hybrid engine"), "{why}");
        assert!(why.to_string().contains("token_embd.weight"), "{why}");
        assert!(admit_weights(false, false).is_ok());
        assert!(admit_weights(true, true).is_ok());
        assert!(admit_weights(false, true).is_ok());
    }

    fn qwen38_27b() -> ModelShapeRepr {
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

    /// **A tensor group starts under the host's plan** (the regression of df2791b9): the default plan (every role
    /// preferred native) and an exact recurrent state (required, `f32` or native) are answered as the native path is,
    /// the engine's prompt pass priced whatever chunk the query named; a lower state storage, which a group's ranks do
    /// not compute, and a role the backend does not compute, are refused by name.
    #[test]
    fn a_tensor_placement_under_a_plan_answers_or_refuses_by_name() {
        use crate::plugin::precision::{PLAN_BF16, PLAN_F32};
        use tenta_core_types::encoding_code::PLAN_FP16;
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let shape = qwen38_27b();
        let native = tensor_placement(
            &shape,
            &TensorPlacementQueryRepr {
                chunk_tokens: placement::NVIDIA_PROMPT_PASS,
                ..query(4)
            },
            None,
            None,
        )
        .unwrap();
        let ask = |role: u32, requirement: u32, encoding: u32| {
            Role::request(role, requirement, encoding, [0; 4])
        };
        let default = [
            ask(role::RECURRENT_STATE, Role::PREFERRED, Role::NATIVE),
            ask(role::ATTENTION_QK, Role::PREFERRED, Role::NATIVE),
        ];
        assert_eq!(
            tensor_placement_planned(&shape, &query(4), &default, None, None).unwrap(),
            native
        );
        for exact in [Role::NATIVE, PLAN_F32] {
            let plan = [ask(role::RECURRENT_STATE, Role::REQUIRED, exact)];
            assert_eq!(
                tensor_placement_planned(&shape, &query(4), &plan, None, None).unwrap(),
                native
            );
        }
        // a chunk the query named does not move the priced prompt pass
        let long = TensorPlacementQueryRepr::new(4, (1, 1), 4, 8192, 512);
        assert_eq!(
            tensor_placement_planned(&shape, &long, &default, None, None).unwrap(),
            native
        );
        for lower in [PLAN_FP16, PLAN_BF16] {
            let plan = [ask(role::RECURRENT_STATE, Role::REQUIRED, lower)];
            let why = tensor_placement_planned(&shape, &query(4), &plan, None, None).unwrap_err();
            assert!(why.contains("recurrent state exact"), "{why}");
        }
        let fp8 = [ask(
            role::RECURRENT_STATE,
            Role::REQUIRED,
            tenta_core_types::encoding_code::PLAN_FP8_E4M3,
        )];
        assert!(tensor_placement_planned(&shape, &query(4), &fp8, None, None).is_err());
    }

    fn query(ranks: u32) -> TensorPlacementQueryRepr {
        TensorPlacementQueryRepr::new(ranks, (1, 1), 4, 8192, 256)
    }

    /// **Four ranks of the 27B, answered from the shape alone**: the query-head split, one key/value head each, a
    /// block a quarter of one card's, the residency rule's 6,687,228,416 bytes of weights a rank, the exchange of 256
    /// rows of 5120 f32 (four halves; the rows of a pass) and its flag block, and a working set below one card's (a rank holds a quarter
    /// of the recurrent state) with no key-split prompt workspace (a rank holds the one-row attention). The ABI's own
    /// admission takes the answer.
    #[test]
    fn four_ranks_of_the_27b_are_answered_from_the_shape_and_admitted() {
        let shape = qwen38_27b();
        let answer = tensor_placement(&shape, &query(4), None, None).unwrap();
        tenta_device::plugin::repr::admit_tensor_placement(&query(4), 4, &answer).unwrap();
        // the rows a pass steps: the widest of the batch and the prompt pass the placement allows
        let limits = placement::engine_limits_rows(
            4,
            8192,
            256,
            placement::packed_prompt_rows(&placement::engine_shape(&shape).unwrap(), None, None, 1),
            None,
        )
        .unwrap();
        let rows = limits.max_rows as u64;
        // a rank records every count up to its seats and the spare ones, of 1,683 nodes, against one card's budget of graphs
        // of the drafter's pass's 1,428 nodes
        let graphs = ((limits.seats + crate::engine::GRAPH_SPARE_COUNTS) as u64
            * crate::engine::graph_bytes_of_nodes(1683))
        .saturating_sub(
            crate::engine::graph_budget_counts(1) as u64
                * crate::engine::graph_bytes_of_nodes(crate::engine::drafter_pass_graph_nodes(
                    48, 16, 1,
                )),
        );
        let one_card = one_card_working(&shape, &query(4));
        let block = placement::kv_block_bytes(&shape, 1, 1, true).unwrap();
        let rank_shape = crate::tp::rank_shapes(&placement::engine_shape(&shape).unwrap(), 4)
            .unwrap()
            .remove(0);
        // a rank's own figures at the load's limits (its table row one block past the window)
        let loaded = EngineLimits {
            max_blocks: limits.max_blocks + 1,
            ..limits
        };
        let rank_working = rank_shape.working_bytes(&loaded);
        let rank_split = rank_shape.split_workspace_held(&loaded) as u64;
        let rank_parts = rank_shape.working_parts(
            &loaded,
            4,
            (
                tenta_cache::one_budget::PoolMode::Seats,
                None,
                crate::engine::GraphWeights::KQuant,
            ),
            false,
        );
        let rank_allocations = (rank_parts.pass_scratch.len() + rank_parts.graphs.len()) as u64;
        assert!(rank_parts.code.is_empty() && rank_parts.exchange.is_empty());
        for (rank, placed) in answer.iter().enumerate() {
            assert_eq!(placed.rank as usize, rank);
            assert_eq!(placed.layout, TensorPlacementRepr::LAYOUT_KEY_HEADS);
            assert_eq!(placed.cached_key_heads, 1);
            assert_eq!(
                placed.cache_bytes_per_block * 4,
                block.key_bytes_per_block + block.value_bytes_per_block
            );
            assert_eq!(placed.weight_bytes, 6_687_228_416);
            // the inbox and the flag block, which takes a granule
            assert_eq!(placed.exchange_bytes, 16 * rows * 5120 + (2 << 20) + graphs);
            assert!(placed.working_bytes < one_card.bytes);
            // the rank's own allocations alone: the key-split prompt attention's workspace (256 rows, 6 query heads of
            // 256, 3 splits of 4,096 positions over the 8,192-position window and the one block the load's table row
            // adds, 260 floats a record) is priced nowhere, since a rank of the 27B holds the one-row attention and
            // never allocates it (the 3090 pair's ranks were priced 830,668,800 bytes a card of it they never held)
            assert_eq!(placed.working_allocations, rank_allocations);
            assert!(rank_shape.one_row_attention());
            assert_eq!(
                rank_shape.split_workspace_bytes(&loaded) as u64,
                4 * 256 * 6 * 3 * 260
            );
            assert_eq!(rank_split, 0);
            // the rank's buffers and the split workspace, each allocation in whole pages (the shared model's pricing)
            let page = placement::nvidia_charge().page;
            assert!(placed.working_bytes >= rank_working + rank_split);
            assert!(
                placed.working_bytes - (rank_working + rank_split)
                    < placed.working_allocations * page
            );
            assert_eq!(placed.working_bytes % page, 0);
        }
        let pair = tensor_placement(&shape, &query(2), None, None).unwrap();
        tenta_device::plugin::repr::admit_tensor_placement(&query(2), 4, &pair).unwrap();
        assert!(pair.iter().all(|rank| rank.weight_bytes == 10_560_001_024));
    }

    /// **A rank's buffers are priced at the load's table row** (one block past the window, `plan_workspace`): a rank of
    /// the 27B pair at 131,072 positions and 1,024 rows, whose two rotary tables and block table each cross a 2 MiB
    /// granule past the window's figure, is priced 6 MiB more than at the window's, and the group's working figure is
    /// its widest rank's at the load's limits beside the exchange (no split workspace: a rank of the 27B holds the
    /// one-row attention).
    /// **Mutation caught:** the ranks' buffers priced at the window's limits (the reviewed tree's figure).
    #[test]
    fn a_ranks_buffers_are_priced_at_the_loads_table_row() {
        let engine = placement::engine_shape(&qwen38_27b()).unwrap();
        let limits = placement::engine_limits_rows(1, 131_072, 1024, 1024, None).unwrap();
        let loaded = EngineLimits {
            max_blocks: limits.max_blocks + 1,
            ..limits
        };
        let ranks = crate::tp::rank_shapes(&engine, 2).unwrap();
        let widest = |at: &EngineLimits| {
            ranks
                .iter()
                .map(|rank| rank.working_bytes(at))
                .max()
                .unwrap()
        };
        assert_eq!(widest(&loaded) - widest(&limits), 6 << 20);
        assert_eq!(
            placement::tensor_rank_working_bytes(&engine, 2, &limits),
            Some(widest(&loaded) + crate::tp::exchange_bytes(&engine, &limits, 2))
        );
    }

    /// **A rank's exchange charges the graphs it records, not the most it could**: a rank records every decode count up to
    /// its seats and the spare ones, so the graph part of the exchange follows the seats until the 64-count list is full and
    /// is then the fixed budget; the charge never falls under the graphs the rank records beyond the one card's part that
    /// the working set already holds. The 27B on a group of four at 1, 32, 64 and 128 seats (measured on four 3090s: with
    /// one seat the plan held 771 MiB more than the cards, with the whole list 16 MiB).
    /// **Mutation caught:** the graph budget charged whole at every seat count.
    #[test]
    fn a_ranks_exchange_charges_the_graphs_it_records() {
        let shape = qwen38_27b();
        let engine = placement::engine_shape(&shape).unwrap();
        let exchange_at = |seats: u64| {
            let query = TensorPlacementQueryRepr::new(4, (1, 1), seats, 8192, 256);
            tensor_placement(&shape, &query, None, None).unwrap()[0].exchange_bytes
        };
        let limits_of = |seats: u64| {
            placement::engine_limits_rows(
                seats,
                8192,
                256,
                placement::packed_prompt_rows(&engine, None, None, 1),
                None,
            )
            .unwrap()
        };
        let graph = crate::engine::graph_bytes_of_nodes(1683);
        let one_card = engine.graph_bytes();
        let inbox = |seats: u64| {
            exchange_at(seats)
                - engine
                    .recorded_graph_bytes(4, &limits_of(seats))
                    .saturating_sub(one_card)
        };
        // the inbox and flags are the same at every seat count
        assert_eq!(inbox(1), inbox(128));
        let graphs = |seats: u64| exchange_at(seats) - inbox(seats);
        assert_eq!(graphs(1), 0);
        assert_eq!(graphs(32), (32 + 2) * graph - one_card);
        assert_eq!(graphs(64), (64 + 2) * graph - one_card);
        assert_eq!(graphs(128), graphs(64));
        assert_eq!(graphs(128), engine.warm_graph_bytes(4) - one_card);
        assert!(graphs(32) < graphs(64));
    }

    /// Three ranks (no whole pieces of the canonical eight), more than four (one key/value head a rank), a cache pair
    /// other than f16's or E4M3's and a pass past the engine's are refused, each with its reason. **An E4M3 pair is
    /// placed** (the group's E4M3 pool, ADR-0050 amendment of 2026-12-16), each rank's block its codes' bytes
    /// (`engine::pool_block_bytes_of`), less than the f16 block's.
    #[test]
    fn a_group_the_engine_does_not_run_is_refused_by_name() {
        let shape = qwen38_27b();
        assert!(
            tensor_placement(&shape, &query(3), None, None)
                .unwrap_err()
                .contains("canonical")
        );
        assert!(
            tensor_placement(&shape, &query(8), None, None)
                .unwrap_err()
                .contains("at most 4")
        );
        let fp8 = TensorPlacementQueryRepr::new(4, (3, 3), 4, 8192, 256);
        let codes = tensor_placement(&shape, &fp8, None, None).unwrap();
        let half = tensor_placement(&shape, &query(4), None, None).unwrap();
        for (code, half) in codes.iter().zip(&half) {
            let rank = crate::tp::rank_shapes(&placement::engine_shape(&shape).unwrap(), 4)
                .unwrap()[code.rank as usize];
            assert_eq!(
                code.cache_bytes_per_block,
                crate::engine::pool_block_bytes_of(&rank, true)
            );
            assert!(code.cache_bytes_per_block < half.cache_bytes_per_block);
        }
        let mixed = TensorPlacementQueryRepr::new(4, (1, 3), 4, 8192, 256);
        assert!(
            tensor_placement(&shape, &mixed, None, None)
                .unwrap_err()
                .contains("f16")
        );
        // a pass past the engine's longest is refused; 512 and 1,024 rows are passes it runs
        let wide = TensorPlacementQueryRepr::new(4, (1, 1), 4, 8192, 2048);
        assert!(
            tensor_placement(&shape, &wide, None, None)
                .unwrap_err()
                .contains("pass")
        );
        let runs = TensorPlacementQueryRepr::new(4, (1, 1), 4, 8192, 1024);
        assert!(tensor_placement(&shape, &runs, None, None).is_ok());
    }

    /// **Only ranks that hold alike are placed by topology**: the 27B's four ranks (shards of 248,320 head rows) hold
    /// alike past rank zero, as a pair does; a rank 2 that holds a tile more of the head than rank 1, a rank 3 of
    /// another shape, or figures of two lengths do not. **Mutation caught:** the weights left out of the comparison.
    #[test]
    fn only_ranks_that_hold_alike_are_placed_by_topology() {
        let shape = placement::engine_shape(&qwen38_27b()).unwrap();
        for ranks in [2, 4] {
            let shapes = crate::tp::rank_shapes(&shape, ranks).unwrap();
            let weights = crate::tp::rank_weight_bytes(&shape, ranks).unwrap();
            assert!(ranks_alike(&shapes, &weights), "{ranks} ranks");
        }
        let shapes = crate::tp::rank_shapes(&shape, 4).unwrap();
        let weights = crate::tp::rank_weight_bytes(&shape, 4).unwrap();
        let mut more = weights.clone();
        more[2] += 16 * u64::from(shape.hidden) / 2;
        assert!(!ranks_alike(&shapes, &more), "a tile more of the head");
        let mut other = shapes.clone();
        other[3].vocabulary -= 16;
        assert!(!ranks_alike(&other, &weights), "another shape");
        assert!(
            !ranks_alike(&shapes[..3], &weights),
            "figures of two lengths"
        );
    }

    /// **The ledger is held to the placement**: a rank that read the placement's bytes passes, one that read any
    /// other figure (or a group of another size) is refused, naming the rank and both figures.
    #[test]
    fn a_rank_that_read_other_weights_than_its_placement_is_refused_by_name() {
        let shape = placement::engine_shape(&qwen38_27b()).unwrap();
        let expected = crate::tp::rank_weight_bytes(&shape, 4).unwrap();
        let answered: Vec<u64> = tensor_placement(&qwen38_27b(), &query(4), None, None)
            .unwrap()
            .iter()
            .map(|rank| rank.weight_bytes)
            .collect();
        assert_eq!(answered, expected);
        let names: Vec<String> = (0..4).map(|rank| format!("0000:0{rank}:00.0")).collect();
        hold_to_placement(&expected, &answered, &names).unwrap();
        let mut short = expected.clone();
        short[2] -= 4096;
        let refusal = hold_to_placement(&short, &answered, &names)
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("rank 2 of the tensor group (card 0000:02:00.0)"),
            "{refusal}"
        );
        assert!(refusal.contains(&answered[2].to_string()), "{refusal}");
        assert!(hold_to_placement(&expected[..2], &answered, &names).is_err());
    }

    /// The measured links cross as the peer road, measured, one a pair in the ABI's order, each rank at the host's
    /// index: under the order 0, 3, 1, 2 the link the seal timed between ranks 1 and 2 is the host's 3 and 1.
    #[test]
    fn measured_links_are_the_peer_road_in_pair_order() {
        let figures: Vec<crate::tp::MeasuredPeerLink> =
            [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
                .into_iter()
                .map(|(a, b)| crate::tp::MeasuredPeerLink {
                    rank_a: a,
                    rank_b: b,
                    latency_ns: 9_000,
                    bytes_per_second: 26_000_000_000,
                })
                .collect();
        let links = links_of(&figures, &[0, 1, 2, 3]);
        tenta_device::plugin::repr::admit_tensor_links(&links).unwrap();
        assert!(
            links
                .iter()
                .all(|link| link.road == TensorLinkRepr::ROAD_PEER && link.measured == 1)
        );
        let mut timed = figures.clone();
        timed[3].bytes_per_second = 11_000_000_000;
        let placed = links_of(&timed, &[0, 3, 1, 2]);
        tenta_device::plugin::repr::admit_tensor_links(&placed).unwrap();
        let slow: Vec<(u32, u32)> = placed
            .iter()
            .filter(|link| link.bytes_per_second == 11_000_000_000)
            .map(|link| (link.rank_a, link.rank_b))
            .collect();
        assert_eq!(slow, [(1, 3)]);
    }

    fn bielik_7b() -> ModelShapeRepr {
        ModelShapeRepr {
            layers: 40,
            hidden: 4096,
            feed_forward: 14_336,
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
            ..qwen38_27b()
        }
    }

    /// **Qwen4-35B-A3B's shape as the host's word** (`qwen4exp` GGUF's figures, `stream::tests`' engine): 40 layers, every
    /// fourth a QSA layer of 2 key heads of 256, the routed block's 256 experts of 512 (top 8) and a shared one, and the
    /// stream block's 4 branches of rank 256, the indexer's 4 heads of 128 over blocks of 4 and the table's 16 heads of
    /// 128 at layer 1.
    fn qwen4_35b_a3b() -> ModelShapeRepr {
        ModelShapeRepr {
            layers: 40,
            hidden: 2048,
            feed_forward: 512,
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            kv_elements: 512,
            recurrence_value_heads: 32,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr {
                moe_present: 1,
                expert_count: 256,
                top_k: 8,
                expert_width: 512,
                shared_experts: 1,
                shared_width: 512,
                moe_layers: 40,
                shared_gate: 1,
            },
            stream: ::tenta_device::plugin::repr::StreamShapeRepr {
                stream_present: 1,
                branches: 4,
                branch_rank: 256,
                index_heads: 4,
                index_kv_heads: 1,
                index_head_dim: 128,
                index_budget: 2048,
                index_block: 4,
                table_layer: 1,
                table_rows: 1 << 20,
                table_width: 128,
                table_heads: 16,
                table_conv_kernel: 4,
                table_conv_dilation: 3,
                draft_layers: 0,
                reserved: 0,
            },
            ..qwen38_27b()
        }
    }

    /// **A host KV store grant that holds no block past the store's spare is left untaken, and the pricing word prices no
    /// store for it** (ADR-0069 amendment of 2026-11-25, decision 6: a grant is an offer): on the dense engine (Bielik 7B,
    /// two blocks of its 40 layers are 5 MiB), the hybrid (the 27B) and the stream engine (Qwen4-35B-A3B, two blocks of its
    /// 10 QSA layers' keys, values and 1,024-byte indexer lanes are 660 KiB), a grant a byte under two blocks of every
    /// attention layer is no cut at the seal and none at the word, and two blocks are one block past the pool at both.
    /// **Mutation.** Refuse the grant at the seal, let the store's cut take a grant of no block past its spare, or leave a
    /// slot's lanes out of the stream engine's: this fails.
    #[test]
    fn a_host_store_grant_that_holds_no_block_is_left_untaken_and_priced_as_none() {
        let asked = (1_u64, 8_192_u64, 256_u64);
        let card = (24_u64 << 30, (8, 6));
        for (shape, least, lane) in [
            (bielik_7b(), 5_u64 << 20, 0),
            (qwen38_27b(), 2 << 20, 0),
            (qwen4_35b_a3b(), 2 * 10 * (32_768 + 1_024), 1_024),
        ] {
            let engine = crate::plugin::placement::engine_shape(&shape).expect("an engine shape");
            let limits = crate::plugin::placement::working_limits(
                &engine,
                asked,
                None,
                Some(card.0),
                Some(card.1),
            )
            .expect("limits");
            let layers = (
                engine.attention_layers(),
                crate::engine::pool_block_bytes_of(&engine, false),
            );
            assert_eq!(
                crate::engine::streamed_store_bytes(layers.0, (layers.1, lane), 1),
                least
            );
            // the seal's cut: a slot of every layer's keys, values and lane
            let layers = (layers.0, layers.1 + lane);
            let word = |granted| {
                crate::plugin::placement::planned_streamed_cut(
                    &shape, granted, asked, None, card, false, None,
                )
            };
            assert_eq!(
                store_cut_of_grant(least - 1, layers, &limits, false).expect("no refusal"),
                None,
                "{least}: left untaken"
            );
            assert_eq!(word(least - 1), None, "{least}: priced as no store");
            let (total, cut) = store_cut_of_grant(least, layers, &limits, false)
                .expect("no refusal")
                .expect("a cut");
            assert_eq!(total, limits.pool_blocks + 1);
            assert_eq!(cut.resident_blocks, limits.pool_blocks as u64);
            let priced = word(least).expect("a priced store");
            assert_eq!(priced.pool_blocks - priced.resident_blocks, 1);
            assert_eq!(priced.lane_bytes, lane);
        }
    }

    /// **The stream engine's host store is cut, taken and priced with every QSA layer's indexer lane** (role 19 under
    /// the one byte budget): a grant of `n` slots of Qwen4-35B-A3B's 10 layers' keys, values and lanes cuts `n` blocks
    /// past the pool at the seal and at the word (a byte less, `n - 1`); the take the seal echoes, the store's bytes with
    /// its spare slot (`kv_stream::host_store_bytes` over its lanes, what `KvStreamSide::host_capacity` answers, here
    /// through `engine::streamed_store_bytes`), is the
    /// word's `host_held_bytes` of the cut; the one-budget working set adds exactly that host memory and the card's page
    /// tables for it, the seats' mode none; and a plan naming a disk tier below it (role 21) is refused by name.
    /// **Mutation.** Price or cut a slot without its lanes, take a store outside the one budget, or let role 21 through:
    /// this fails.
    #[test]
    fn the_stream_engines_host_store_is_cut_taken_and_priced_with_its_lanes() {
        use tenta_cache::one_budget::PoolMode;
        let shape = qwen4_35b_a3b();
        let asked = (8_u64, 65_536_u64, 2_048_u64);
        let card = (24_u64 << 30, (8, 6));
        let engine = crate::plugin::placement::engine_shape(&shape).expect("an engine shape");
        let limits = crate::plugin::placement::working_limits(
            &engine,
            asked,
            None,
            Some(card.0),
            Some(card.1),
        )
        .expect("limits");
        let (layers, side, lane) = (10_usize, 16_384_usize, 1_024_usize);
        assert_eq!(engine.attention_layers(), layers);
        let store = |slots: usize| {
            crate::engine::streamed_store_bytes(
                layers,
                (2 * side as u64, lane as u64),
                slots as u64,
            )
        };
        let slots = 30_000;
        let granted = store(slots);
        assert_eq!(granted, (slots as u64 + 1) * (20 * 16_384 + 10 * 1_024));
        let per_layer = (layers, 2 * side as u64 + lane as u64);
        let (total, cut) = store_cut_of_grant(granted, per_layer, &limits, false)
            .expect("no refusal")
            .expect("a cut");
        assert_eq!(total - limits.pool_blocks, slots);
        let (short, _) = store_cut_of_grant(granted - 1, per_layer, &limits, false)
            .expect("no refusal")
            .expect("a cut");
        assert_eq!(short - limits.pool_blocks, slots - 1);
        let word = crate::plugin::placement::planned_streamed_cut(
            &shape, granted, asked, None, card, false, None,
        )
        .expect("a priced store");
        assert_eq!(
            (word.pool_blocks - word.resident_blocks, word.lane_bytes),
            (slots as u64, lane as u64)
        );
        assert_eq!(cut.pool_blocks - cut.resident_blocks, slots as u64);
        assert_eq!(
            crate::plugin::placement::host_held_bytes(&engine, Some(word)),
            store(slots),
            "the take is the word's price"
        );
        let at = |mode, streamed| {
            crate::plugin::placement::working_set_in_mode(
                mode,
                &shape,
                asked,
                4,
                None,
                Some(card.0),
                Some(card.1),
                streamed,
                false,
            )
            .expect("a working set")
        };
        let (none, priced) = (
            at(PoolMode::OneBudget, None),
            at(PoolMode::OneBudget, Some(word)),
        );
        assert_eq!(priced.host_held_bytes - none.host_held_bytes, store(slots));
        assert!(
            priced.bytes > none.bytes,
            "the store's page tables are priced"
        );
        let seats = at(PoolMode::Seats, Some(word));
        assert_eq!(
            seats.host_held_bytes,
            at(PoolMode::Seats, None).host_held_bytes,
            "no store outside the one budget"
        );
        let disk = [tenta_device::plugin::repr::PrecisionRoleRepr::request(
            tenta_device::plugin::repr::precision_role::KV_DISK_STORE,
            tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED,
            tenta_device::plugin::repr::PrecisionRoleRepr::NATIVE,
            [1 << 30, 0, 0, 0],
        )];
        assert_eq!(
            crate::plugin::placement::stream_plan_refusal(&disk, false),
            Some(crate::plugin::placement::STREAM_NO_DISK_TIER)
        );
        assert_eq!(
            crate::plugin::placement::stream_plan_refusal(&[], false),
            None
        );
    }

    /// Admission must stop a required exact role before a sliced model can
    /// be loaded. A valid INT8 request reaches all four priced grid ranks.
    #[test]
    fn muse_grid_admission_respects_exact_activation_roles() {
        use crate::plugin::precision::{self, ActivationChoice, PLAN_F32, PLAN_INT8};
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let metadata = crate::tp::muse_glimmer_group::metadata_30b();
        let manifest = crate::tp::layered_group::layered_manifest(&metadata).unwrap();
        let wire = crate::plugin::model_load::shape_repr(&metadata.shape);
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let query = TensorPlacementQueryRepr::new(4, (fp16, fp16), 4, 4096, 256);
        let admit = |plan: &[Role]| {
            muse_glimmer_tensor_placement(
                &wire,
                &manifest,
                &query,
                (None, plan),
                (None, Some((8, 6)), false),
            )
        };
        let request = |which, encoding| Role::request(which, Role::REQUIRED, encoding, [0; 4]);
        let pair = [
            request(role::PROMPT_ACTIVATION, PLAN_INT8),
            request(role::DECODE_ACTIVATION, PLAN_INT8),
        ];
        for index in 0..2 {
            for exact in [Role::NATIVE, PLAN_F32] {
                let mut plan = pair;
                plan[index] = request(pair[index].role, exact);
                assert_eq!(
                    admit(&plan).unwrap_err(),
                    crate::dense::muse_glimmer::MUSE_GLIMMER_EXACT_REFUSED
                );
            }
        }
        let ranks = admit(&pair).unwrap();
        tenta_device::plugin::repr::admit_tensor_placement(&query, wire.kv_heads, &ranks).unwrap();
        assert_eq!(ranks.len(), 4);
        assert!(
            ranks
                .iter()
                .all(|r| r.layout == TensorPlacementRepr::LAYOUT_GRID && r.slices == 2)
        );
        let (_, effective) =
            precision::resolve(&pair, true, ActivationChoice::MuseGlimmerToken).unwrap();
        assert_eq!(effective.len(), 2);
        assert!(
            effective
                .iter()
                .all(|r| r.honoured() && r.encoding == PLAN_INT8)
        );
    }

    /// **A Muse Glimmer group's placement is what its ranks hold, and the host admits it** (the 30B, ADR-0049 amendment
    /// of 2026-12-19): on two cards each rank caches one of the two key heads (a key-head split), its block half the
    /// model's, its weights its cut's on the card and under the whole model's, its exchange a partial row's areas; on four
    /// the grid of two key-head groups by two slices, each rank's block what its pool lays (its key-head group's rows,
    /// one rank block of sixteen positions a table block of 32: its slice's data, every layer's place the key head the
    /// residency caches on it) and its weights under a pair rank's; an E4M3 cache is refused by name.
    ///
    /// **Mutation caught:** a rank's block priced as the whole model's, the grid's pool laid by the model's rows (twice
    /// its slice's data), or its weights as the whole's.
    #[test]
    fn a_muse_glimmer_groups_placement_is_what_its_ranks_hold() {
        let metadata = crate::tp::muse_glimmer_group::metadata_30b();
        let manifest = crate::tp::layered_group::layered_manifest(&metadata).expect("the manifest");
        let model = crate::tp::layered_group::layered_model(&metadata).expect("the model");
        let wire = crate::plugin::model_load::shape_repr(&metadata.shape);
        // the load's model (`ModelLoad::dense_shard_model`, the snapshot's wire shape) is the one the placement prices
        assert_eq!(
            tenta_tensor_parallel::residency::ShapeFacts::of_abi(
                &wire,
                tenta_tensor_parallel::residency::ShardEngine::Dense
            )
            .expect("the wire's facts"),
            tenta_tensor_parallel::residency::ShapeFacts::of_dense(&metadata.shape)
        );
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let place = |ranks: u32, encoding: u32| {
            muse_glimmer_tensor_placement(
                &wire,
                &manifest,
                &TensorPlacementQueryRepr::new(ranks, (encoding, encoding), 4, 4096, 256),
                (None, &[]),
                (None, Some((8, 6)), false),
            )
        };
        let query = TensorPlacementQueryRepr::new(2, (fp16, fp16), 4, 4096, 256);
        let answer = place(2, fp16).expect("the pair's placement");
        tenta_device::plugin::repr::admit_tensor_placement(&query, wire.kv_heads, &answer)
            .expect("the host admits the pair's placement");
        let rows = |shape: &tenta_core_types::ModelShape| {
            let rows = tenta_pool_runtime::KvRows::of(shape).expect("rows");
            (
                rows.rows() as u64,
                rows.block_bytes(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS), 2)
                    .expect("a block"),
            )
        };
        let (whole_rows, whole_side) = rows(&metadata.shape);
        let whole_weights = crate::engine::weights_on_card_bytes(
            &manifest.profile.name,
            &manifest.tensors,
            None,
            false,
            0,
        )
        .expect("the whole weights");
        assert_eq!(answer.len(), 2);
        for (rank, placed) in answer.iter().enumerate() {
            assert_eq!(placed.layout, TensorPlacementRepr::LAYOUT_KEY_HEADS);
            assert_eq!(
                (placed.cached_key_heads, placed.key_groups, placed.slices),
                (1, 1, 1)
            );
            let own =
                tenta_tensor_parallel::residency::layered_pool_shape(&metadata.shape, rank, 2)
                    .expect("the rank's pool shape");
            let (own_rows, own_side) = rows(&own);
            assert_eq!(
                placed.cache_bytes_per_block,
                (2 * own_side * own_rows).div_ceil(whole_rows)
            );
            assert!(placed.cache_bytes_per_block < 2 * whole_side);
            assert_eq!(
                placed.weight_bytes,
                crate::tp::DenseCut::of(&model, rank, 2)
                    .and_then(|cut| cut.rank_weights_on_card(
                        &manifest.profile.name,
                        &manifest.tensors,
                        false
                    ))
                    .expect("the rank's weights")
            );
            assert!(placed.weight_bytes < whole_weights);
            assert!(placed.exchange_bytes > 0 && placed.working_bytes > 0);
        }
        // **the grid of four**: two key-head groups by two slices, each rank its group's key head over every other
        // block, its pool laid by its group's rows (`residency::layered_pool_shape`), its weights its cut's, its exchange
        // a slice record row's past a partial row's
        let grid_query = TensorPlacementQueryRepr::new(4, (fp16, fp16), 4, 4096, 256);
        let grid = place(4, fp16).expect("the grid's placement");
        assert!(place(8, fp16).unwrap_err().contains("4 sequence slices"));
        crate::tp::layered_group::rank_lanes(&model, &metadata, 4).expect("the grid's lanes");
        tenta_device::plugin::repr::admit_tensor_placement(&grid_query, wire.kv_heads, &grid)
            .expect("the host admits the grid's placement");
        assert_eq!(grid.len(), 4);
        for (rank, placed) in grid.iter().enumerate() {
            assert_eq!(placed.layout, TensorPlacementRepr::LAYOUT_GRID);
            assert_eq!(
                (placed.cached_key_heads, placed.key_groups, placed.slices),
                (1, 2, 2)
            );
            // what the rank's pool lays (`dense::layered::layered_pools`: a block of sixteen positions of the pool's row,
            // a side, one a table block of 16 · s) over the host's blocks of sixteen positions, keys and values: the answer
            let own =
                tenta_tensor_parallel::residency::layered_pool_shape(&metadata.shape, rank, 4)
                    .expect("the grid rank's pool shape");
            let pitch = tenta_pool_runtime::KvRows::of(&own)
                .expect("rows")
                .row_elements() as u64;
            let laid_a_table_block =
                2 * pitch * u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS) * 2;
            assert_eq!(placed.cache_bytes_per_block, laid_a_table_block / 2);
            // the slice's data: its sixteen positions of its group's one key head of 128 a table block
            let data_a_table_block =
                2 * 128 * u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS) * 2;
            assert_eq!(laid_a_table_block, data_a_table_block);
            assert_eq!(placed.cache_bytes_per_block, 4_096);
            // every caching layer's place the key head the residency caches on the rank, its table block the bytes
            // `rank_block_bytes` charges it over the layer's slices (no lane read in tiles: both kinds are sliced)
            let facts = tenta_tensor_parallel::residency::ShapeFacts::of_dense(&metadata.shape);
            let rows = tenta_pool_runtime::KvRows::of(&own).expect("rows");
            for layer in 0..metadata.shape.layers {
                let inputs = tenta_tensor_parallel::residency::AttentionInputs::default();
                let keys = tenta_tensor_parallel::residency::layer_cache_key_heads(
                    &facts, layer, 4, inputs,
                )[rank];
                if keys == 0 {
                    continue;
                }
                let layer_facts = facts.of_layer(layer);
                let place = rows.place(layer).expect("a caching layer's place");
                assert_eq!(place.width, keys * layer_facts.head_dim, "layer {layer}");
                let slices =
                    tenta_tensor_parallel::residency::layer_cache_slices(&facts, layer, 4, inputs)
                        [rank];
                let block = crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
                let whole =
                    (layer_facts.kv_heads * layer_facts.head_dim * block * slices * 4) as u64;
                assert_eq!(
                    (place.width * block * 4) as u64,
                    tenta_tensor_parallel::residency::rank_block_bytes(
                        whole,
                        layer_facts.kv_heads,
                        keys,
                        slices
                    ),
                    "layer {layer}"
                );
            }
            assert_eq!(
                placed.weight_bytes,
                crate::tp::DenseCut::of(&model, rank, 4)
                    .and_then(|cut| cut.rank_weights_on_card(
                        &manifest.profile.name,
                        &manifest.tensors,
                        false
                    ))
                    .expect("the grid rank's weights")
            );
            assert!(placed.weight_bytes < answer[rank % 2].weight_bytes);
            assert!(placed.exchange_bytes >= answer[0].exchange_bytes);
        }
        assert_eq!(
            place(2, KvBlockBytesRepr::ENCODING_FP8_E4M3),
            Err(placement::MUSE_GLIMMER_HALF_POOL.to_owned())
        );
    }

    /// **A Gemma 4 group's placement is what its ranks hold, and the host admits it** (AMD's
    /// `a_gemma4_groups_placement_is_what_its_ranks_hold`): every closed size's pair answer passes the host's own
    /// `admit_tensor_placement` in key-head shares (E4B, the 31B), and a pair whose ranks would each cache a key head
    /// whole (E2B's one a kind, the 12B's full layers' one) is refused by name; each rank's weights are its cut's on the
    /// card, its exchange the dense group's areas, its block its own rows' over the model's rows.
    ///
    /// **Mutation caught:** the replicated pair answered as key-head shares (the host refuses its cached heads' sum), or
    /// the rank's block priced as the whole model's.
    #[test]
    fn a_gemma4_groups_placement_is_what_its_ranks_hold() {
        use crate::tp::gemma4_group::tests::{metadata_of, model_of};
        let fp16 = KvBlockBytesRepr::ENCODING_FP16;
        let query = TensorPlacementQueryRepr::new(2, (fp16, fp16), 4, 4096, 256);
        for (honest, block) in
            tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let wire = crate::plugin::model_load::shape_repr(&honest);
            let metadata = metadata_of(&block);
            let profile = tenta_execution_artifact::resident_profiles()
                .expect("the registry")
                .iter()
                .find(|profile| profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME)
                .expect("the gemma4-text profile");
            let binding = tenta_execution_artifact::BindingSchemaExpectation {
                id: "decode-v1".to_owned(),
                version: 1,
                hash: tenta_core_types::ContentHash::new(
                    tenta_core_types::SchemaId::new("tentaforge-binding-schema", 1)
                        .expect("schema"),
                    [0; 32],
                ),
            };
            let leaves = metadata
                .sources
                .iter()
                .map(|source| {
                    vec![
                        [0_u8; 32];
                        source
                            .destination_length
                            .div_ceil(tenta_execution_artifact::TREE_CHUNK_BYTES)
                            as usize
                    ]
                })
                .collect();
            let manifest = tenta_execution_artifact::gemma4_manifest(
                &metadata,
                &[],
                profile,
                &binding,
                leaves,
            )
            .expect("the manifest");
            let answered = gemma4_tensor_placement(
                &wire,
                &manifest,
                &query,
                (None, &[]),
                (None, Some((8, 6)), false),
            );
            // E2B's one key head a kind and the 12B's full layers' one are cut in sequence slices (ADR-0049 amendment of
            // 2026-12-12): a grid of one key-head group over two slices, each rank caching every key head over its slice,
            // its block its row's over the slices; the host admits it
            if matches!(honest.layers, 35 | 48) {
                let answer = answered.expect("a sliced pair's placement");
                tenta_device::plugin::repr::admit_tensor_placement(&query, wire.kv_heads, &answer)
                    .expect("the host admits the sliced pair");
                let side = tenta_pool_runtime::KvRows::of(&honest)
                    .and_then(|rows| {
                        rows.block_bytes(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS), 2)
                    })
                    .expect("a block");
                // E2B's widest kind is sliced (a grid); the 12B's is cut by key heads over the sliced table
                let grid = honest.layers == 35;
                for placed in &answer {
                    assert_eq!(
                        placed.layout,
                        if grid {
                            TensorPlacementRepr::LAYOUT_GRID
                        } else {
                            TensorPlacementRepr::LAYOUT_KEY_HEADS
                        }
                    );
                    if grid {
                        assert_eq!((placed.key_groups, placed.slices), (1, 2));
                        assert_eq!(u64::from(placed.cached_key_heads), wire.kv_heads);
                    }
                    assert_eq!(placed.cache_bytes_per_block, (2 * side).div_ceil(2));
                }
                continue;
            }
            let answer = answered.expect("the pair's placement");
            tenta_device::plugin::repr::admit_tensor_placement(&query, wire.kv_heads, &answer)
                .expect("the host admits the pair's placement");
            let replicated = block.layers.iter().all(|layer| layer.kv_heads == 1);
            let model = model_of(&metadata);
            let rows = |shape: &tenta_core_types::ModelShape| {
                let rows = tenta_pool_runtime::KvRows::of(shape).expect("rows");
                (
                    rows.rows() as u64,
                    rows.block_bytes(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS), 2)
                        .expect("a block"),
                )
            };
            let (whole_rows, whole_side) = rows(&honest);
            assert_eq!(answer.len(), 2);
            for (rank, placed) in answer.iter().enumerate() {
                assert_eq!(
                    placed.layout,
                    if replicated {
                        TensorPlacementRepr::LAYOUT_WHOLE
                    } else {
                        TensorPlacementRepr::LAYOUT_KEY_HEADS
                    },
                    "{} layers",
                    honest.layers
                );
                let cut = crate::tp::layered_group::LayeredRankCut::of(&model, &metadata, rank, 2)
                    .expect("the rank's cut");
                assert_eq!(
                    placed.weight_bytes,
                    crate::tp::DenseCut::of(&model, rank, 2)
                        .and_then(|dense| dense.rank_weights_on_card(
                            &manifest.profile.name,
                            &manifest.tensors,
                            false
                        ))
                        .expect("the rank's weights"),
                    "{} layers rank {rank}",
                    honest.layers
                );
                assert!(
                    placed.weight_bytes
                        < crate::engine::weights_on_card_bytes(
                            &manifest.profile.name,
                            &manifest.tensors,
                            None,
                            false,
                            0
                        )
                        .expect("the whole weights")
                );
                let (own_rows, own_side) = rows(&cut.metadata().shape);
                assert_eq!(
                    placed.cache_bytes_per_block,
                    (2 * own_side * own_rows).div_ceil(whole_rows),
                    "{} layers rank {rank}",
                    honest.layers
                );
                assert_eq!(
                    own_side * if replicated { 1 } else { 2 },
                    whole_side,
                    "{} layers",
                    honest.layers
                );
                assert_eq!(
                    u64::from(placed.cached_key_heads),
                    if replicated {
                        wire.kv_heads
                    } else {
                        wire.kv_heads / 2
                    }
                );
            }
        }
    }

    /// **A Gemma 4 group prices on every card the page tables of every rank's registered pieces, stop records too**
    /// (Astra's review of 59a61a3d0): for 2 and 4 ranks of the E4B and the 31B, the group's pieces hold each rank's two
    /// 20-byte stop records, and the table bytes are the sm_86 rule computed here from its own figures (each piece rounded
    /// up to 2 MiB and 512 KiB more, a 224 MiB lead, one 2 MiB page a whole GiB); at the boundary of the 31B's pair the
    /// four stop records take the map past its first GiB.
    ///
    /// **Mutation caught:** a rank's stop records left out (the boundary's page, and their count).
    #[test]
    fn a_gemma4_groups_tables_count_every_ranks_pieces() {
        use crate::tp::gemma4_group::tests::model_of;
        const MIB: u64 = 1 << 20;
        let expected = |pieces: &[u64]| -> u64 {
            let mapped: u64 = pieces
                .iter()
                .filter(|bytes| **bytes > 0)
                .map(|bytes| bytes.div_ceil(2 * MIB) * 2 * MIB + 512 * 1024)
                .sum();
            (mapped + 224 * MIB) / (1024 * MIB) * 2 * MIB
        };
        for (honest, block) in
            tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            if matches!(honest.layers, 35 | 48) {
                continue;
            }
            let metadata = crate::tp::gemma4_group::tests::metadata_of(&block);
            let model = model_of(&metadata);
            let whole = placement::gemma4_engine_of(&honest, &block).expect("the engine shape");
            for (ranks, seats, positions) in
                [(2, 4, 4096), (4, 4, 4096), (2, 8, 32_768), (4, 8, 32_768)]
            {
                // (E4B's key heads do not divide over four cards)
                if ranks == 4 && honest.layers == 42 {
                    continue;
                }
                let limits = placement::working_limits(
                    &whole,
                    (seats, positions, 2048),
                    None,
                    None,
                    Some((8, 6)),
                )
                .expect("the limits");
                let pieces = gemma4_group_registered(&honest, &block, &model, &limits, (1, ranks))
                    .expect("the group's pieces");
                let stops = pieces
                    .iter()
                    .filter(|bytes| **bytes == crate::tp::STOP_RECORD_BYTES as u64)
                    .count();
                assert_eq!(stops, 2 * ranks, "{} layers, {ranks} ranks", honest.layers);
                let tables = crate::plugin::runtime_overhead::registration_table_bytes(
                    Some((8, 6)),
                    pieces.iter().copied(),
                    0,
                );
                assert_eq!(
                    tables,
                    expected(&pieces),
                    "{} layers, {ranks} ranks at {positions}",
                    honest.layers
                );
                // the boundary: a pair at 32,768 positions maps 1,017 MiB with the lead before its four stop records
                // (no page), 1,027 MiB with them (one page a card)
                if (ranks, positions) == (2, 32_768) {
                    let without: Vec<u64> = pieces
                        .iter()
                        .copied()
                        .filter(|bytes| *bytes != crate::tp::STOP_RECORD_BYTES as u64)
                        .collect();
                    assert_eq!(expected(&without), 0, "{} layers", honest.layers);
                    assert_eq!(tables, 2 * MIB, "{} layers", honest.layers);
                }
                if ranks == 4 {
                    assert!(tables >= 2 * MIB, "four ranks of the 31B map past a GiB");
                }
            }
        }
    }
}

/// A refusal before a pass changes state is retryable. Once every rank has
/// uploaded rows, identical errors can leave the exchange healthy, but the
/// capacity probe after PARTIAL must report loss even on an unrelated seat.
#[test]
#[ignore = "opens two CUDA cards and reads Meta's Muse Glimmer Q4_K file"]
fn dense_pass_fault_fences_unaffected_seats() {
    use super::serving::{PrefillChunkIn, ServedModel};
    use tenta_device::plugin::{
        Status,
        repr::{GreedyPickRepr, SeatAcquireRepr, WorkspacePolicyRepr},
    };
    let Some(ordinals) = crate::plugin::test_cards_or_skip(&[0, 1], 2) else {
        return;
    };
    let driver = crate::driver::Driver::load().unwrap();
    let cards = ordinals
        .iter()
        .take(2)
        .map(|&i| driver.open(i).unwrap())
        .collect::<Vec<_>>();
    let image = crate::muse_image::Image::read();
    let model = crate::tp::layered_group::layered_model(&image.metadata).unwrap();
    let shape = crate::plugin::muse_glimmer_engine_of(
        &image.metadata.shape,
        image.metadata.muse_glimmer.as_ref().unwrap(),
    )
    .unwrap();
    let limits = EngineLimits {
        seats: 2,
        max_blocks: 8,
        pool_blocks: 64,
        max_rows: 32,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
        pool_reserved: 0,
        pool_value: 1024,
        weights_on_card_kind: 0,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: 128,
        prefill_chunk_tokens: 32,
    };
    let chunk = |slot| PrefillChunkIn {
        slot,
        decides: true,
        decode_row: false,
        first: 0,
        tokens: vec![13; 32],
        prompt_end: 32,
    };
    for (greedy, asymmetric) in [(false, false), (true, false), (true, true)] {
        let mut engine = TensorGroup::<crate::dense::DenseEngine>::from_muse_glimmer(
            &cards,
            &image.metadata,
            &(image.weights.as_slice(), image.constants.as_slice()),
            &model,
            limits,
            None,
        )
        .unwrap();
        let row = crate::engine::StepRow {
            slot: 0,
            position: 0,
            token: u32::MAX,
        };
        assert!(engine.step_prompt(&[row], 1, true).is_err());
        assert!(engine.fenced().is_none());
        // The successful retry below goes through the served model after it
        // has installed its tables. No device pass uses an uninitialised row.
        let engine = NvidiaResidentEngine::DenseGroup(Box::new(NvidiaTensorGroup {
            engine,
            cards: cards.clone(),
            host_ranks: vec![0, 1],
            limits,
            links: Vec::new(),
            fence_told: false,
            kv_e4m3: false,
        }));
        let mut served = ServedModel::new(engine, &shape, &limits).unwrap();
        let first = served.acquire_seat().unwrap().seat;
        let other = served.acquire_seat().unwrap().seat;
        assert_ne!(first, other);
        let mut logits = vec![0.; shape.vocabulary as usize];
        served
            .prefill_rows(&[chunk(first)], &mut [&mut logits])
            .unwrap();
        // Release drops the request's blocks. Only retirement frees the acquired id.
        served.release_seat(first).unwrap();
        assert_eq!(
            served.acquire_seat().unwrap().exhausted,
            SeatAcquireRepr::EXHAUSTED_SEAT_IDS
        );
        served.seat_capacity(first, &policy).unwrap();
        served.seat_capacity(other, &policy).unwrap();
        let NvidiaResidentEngine::DenseGroup(group) = served.engine_mut() else {
            unreachable!()
        };
        let ranks = group.engine.ranks_mut();
        let epoch = ranks[0].exchange_record().unwrap().unwrap().epoch;
        for rank in ranks.iter_mut().take(if asymmetric { 1 } else { 2 }) {
            rank.fail_next_pass_before_launch();
        }
        let started = std::time::Instant::now();
        let failed = if greedy {
            served.prefill_greedy_rows(
                &[chunk(first)],
                &[1],
                &mut [],
                &mut [GreedyPickRepr::default()],
            )
        } else {
            served.prefill_rows(&[chunk(first)], &mut [&mut logits])
        };
        assert_eq!(failed.unwrap_err().status(), Status::PARTIAL);
        let NvidiaResidentEngine::DenseGroup(group) = served.engine_mut() else {
            unreachable!()
        };
        assert!(
            group
                .engine
                .ranks_mut()
                .iter()
                .all(|rank| !rank.pass_failure_pending()),
            "each armed rank reached the injection"
        );
        let records = group
            .engine
            .ranks_mut()
            .iter()
            .map(|rank| rank.exchange_record().unwrap().unwrap())
            .collect::<Vec<_>>();
        let fenced = group.engine.fenced();
        let capacity = served
            .seat_capacity(other, &policy)
            .map(|_| ())
            .map_err(|e| e.status());
        let next = served
            .prefill_rows(&[chunk(other)], &mut [&mut logits])
            .map_err(|e| e.status());
        eprintln!(
            "greedy={greedy} asymmetric={asymmetric} records={records:?} fenced={fenced:?} capacity={capacity:?} next={next:?} elapsed={:?}",
            started.elapsed()
        );
        if asymmetric {
            assert!(
                records.iter().any(|r| r.stopped()),
                "the waiting peer stopped"
            );
        } else {
            assert!(records.iter().all(|r| !r.stopped() && r.epoch == epoch));
        }
        assert!(fenced.is_some());
        assert_eq!(capacity, Err(Status::DEVICE_LOST));
        assert!(next.is_err());
    }
}

/// A real attached drafter must see identical FP32 rows on every rank,
/// including a headless chunk, uneven ownership, and an unaligned tail.
#[cfg(test)]
#[test]
#[ignore = "opens four CUDA cards and reads Muse Glimmer and DFlash2 Q4_K"]
fn muse_prompt_taps_match_on_every_rank() {
    use super::precision::ActivationChoice;
    use tenta_serving::dflash::{CATALOGUE, drafter_by_id, load_pinned, pinned_projections};
    let Some(ordinals) = crate::plugin::test_cards_or_skip(&[0, 1, 2, 3], 4) else {
        return;
    };
    let driver = crate::driver::Driver::load().unwrap();
    let cards = ordinals
        .iter()
        .take(4)
        .map(|&i| driver.open(i).unwrap())
        .collect::<Vec<_>>();
    let image = crate::muse_image::Image::read();
    let model = crate::tp::layered_group::layered_model(&image.metadata).unwrap();

    let lanes = tenta_pool_runtime::KvRows::of(&image.metadata.shape)
        .unwrap()
        .lanes()
        .lanes()
        .len();
    let limits = EngineLimits {
        seats: 2,
        max_blocks: 8,
        pool_blocks: 16 * lanes,
        max_rows: 128,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = TensorGroup::<DenseEngine>::from_muse_glimmer(
        &cards,
        &image.metadata,
        &(image.weights.as_slice(), image.constants.as_slice()),
        &model,
        limits,
        None,
    )
    .unwrap();
    let id = "meta-muse-glimmer-1.5-30b-dflash2-int4-q4k";
    let entry = drafter_by_id(CATALOGUE, id).unwrap();
    let directory = tenta_test_models::path(&format!("drafters/{id}"));
    let draft = load_pinned(entry, std::path::Path::new(directory), 4).unwrap();
    engine
        .attach_layered_drafter(&draft.shape, pinned_projections(entry), &draft.bytes)
        .unwrap();
    for region in 0..2 * lanes {
        let blocks = (0..8).map(|i| (region * 8 + i) as u32).collect::<Vec<_>>();
        engine.set_table_row(region, &blocks).unwrap();
    }
    let mut group = NvidiaTensorGroup {
        engine,
        cards,
        host_ranks: vec![0, 1, 2, 3],
        limits,
        links: Vec::new(),
        fence_told: false,
        kv_e4m3: false,
    };
    for rank in group.engine.ranks_mut() {
        assert!(rank.take_muse_witness().is_empty());
    }
    let mut first = 0;
    for (width, headless) in [(36, true), (44, false), (33, false)] {
        let mut run = |slot, choice| {
            group.set_muse_prompt_precision(choice);
            let rows = (first..first + width)
                .map(|position| crate::engine::StepRow {
                    slot,
                    position,
                    token: 13 + position * 151,
                })
                .collect::<Vec<_>>();
            group
                .engine
                .step_prompt_cut(&rows, width as usize, headless, None)
                .unwrap();
            group
                .engine
                .ranks_mut()
                .iter_mut()
                .map(DenseEngine::take_muse_witness)
                .collect::<Vec<_>>()
        };
        let reference = run(0, ActivationChoice::Fixed);
        let candidate = run(1, ActivationChoice::MuseGlimmerToken);
        assert_eq!(candidate.len(), 4);
        for (rank, (a, b)) in reference.iter().zip(&candidate).enumerate() {
            assert_eq!(a.len(), 6);
            assert_eq!(b.len(), 6);
            for ((x, y), layer) in a.iter().zip(b).zip([1, 13, 25, 37, 49, 51]) {
                assert_eq!((x.0, y.0), (layer, layer));
                assert!(!x.1);
                assert_eq!(y.1, width % 4 == 0);
                assert_eq!(x.2.len(), width as usize * 6656 * 4);
                assert!(
                    x.2 == y.2,
                    "rank {rank}, layer {layer}, first {first}, width {width}"
                );
            }
        }
        first += width;
    }
}
