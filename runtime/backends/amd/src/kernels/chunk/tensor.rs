// =============================================================================
// File: tensor.rs
// Description: Tensor-parallel passes of the dense engine across a group of any number of cards
//              (ADR-0048, option B; ADR-0049 slices S24-5 and S24-7b): the card's shards of the
//              feed-forward and of the attention, which its arena alone holds, the slots it
//              exchanges partial sums and attended rows through, and the plan segments that carry a
//              layer's exchanges and their rank-tree sums.
// Example: let peer = engine.tensor_prepare(0, &[&first_card, &second_card, &third_card])?;
// =============================================================================

//! **What a card does in a tensor-parallel pass.** Every card holds the same embedding, norms and
//! head, and runs them on the same bits. What is split:
//!
//! - **the feed-forward**, each card's share cut by ADR-0049's floor rule over units of 256 rows
//!   (`tenta_tensor_parallel::residency`, halves for a pair, 14/15/15 of Bielik 7B v3's 44 for
//!   three cards): the gate and up projections by their rows, each card computing its share of the
//!   feed-forward width and the gated activation over it, and the down projection by its
//!   contraction over exactly that share, whose partial sums are added;
//! - **the attention, by key heads** (slice S24-7b), wherever the group's cut splits it
//!   ([`dense_cache_split`], held to the residency rule the host charged): each card its floor share
//!   of the eight key heads and the four query heads that read each (`4, 4` on a pair, `2, 3, 3` on
//!   three cards, one each on eight) — its rows of the query, key and value projections, its heads
//!   rotated, appended and attended alone over a cache row of its own key heads, compact. A pair
//!   gathers the attended rows whole on both cards and projects them whole, so its attention and
//!   output projection are one card's bits; past a pair each card projects its own heads' columns
//!   of the output projection into a partial the rank tree adds, as a down projection's are.
//!
//! **What a card holds** (slices S24-5 and S24-7b): its arena is the rank's window of the model —
//! every replicated tensor whole, its rows of each gate and up projection (one run each), its steps
//! of each down projection (one run a row of a row-major plane, a 32-row group of an interleaved
//! one) and, where the attention splits, its rows of each query, key and value projection and past
//! a pair its steps of each output projection, packed — so its shards are addresses of its own arena
//! and nothing is copied. Every pass of the group runs tensor-parallel (a prompt's chunks and a step
//! are at most 256 rows), so no card needs the bytes another rank holds; a pass that would not is
//! refused before a token is uploaded.
//!
//! **The sum** (ADR-0049 rule 2): a pair adds `partial + received`, exact in both directions since
//! two operands commute, as it always did. A group of more than two cards adds its `N` partials by
//! the balanced rank tree over the rank indices (`partition::rank_tree_adds`: `(p0 + p1) + p2` for
//! three, `(p0 + p1) + (p2 + p3)` for four), the same adds in the same order on every card, its own
//! partial at its own rank's leaf, so every card holds the same residual. The tree's order is not
//! one card's (whose product sums every step in one accumulator), so a group of more than two
//! answers its own bits: reproducible on its own topology, not equal to one card's or the pair's
//! (ADR-0049 owner ruling O1).
//!
//! The exchange is a copy of a card's partial into each peer's slot for its rank
//! (`kernels::group`), ordered by barrier-AND packets on the device: a segment of the plan ends
//! with the copies and a handoff signal, the next segment starts with a gate on every peer's
//! signal. **The slot alternates with every exchange the pass cuts** (`group::slot_parity`): a layer
//! whose attention splits cuts two — the attention's gather or output projection, then the
//! feed-forward's — and one whose attention is whole cuts one, so the layer's own parity would hand
//! two cuts in a row one slot. The host publishes every segment of a step and waits once.

use super::*;
use crate::kernels::group::frame::{FrameParts, GroupFrame, SegmentRoad};
use crate::kernels::group::{
    ExchangeMap, GroupCards, ReceiveSlots, SIGNAL_STRIDE, TensorMeeting, TensorPeer, TensorRank,
    TwoShot, admit_cards, pass_word, signal_bank,
};
use crate::kernels::split::{BLOCK_COLUMNS, row_run, row_run_row_major, shard_tensor};
use std::mem::ManuallyDrop;
use std::sync::Arc;
use tenta_tensor_parallel::exchange::ExchangeChoice;
use tenta_tensor_parallel::partition::{
    ExchangeAlgorithm, TreeAdd, key_head_shares, rank_tree_adds,
};
use tenta_tensor_parallel::residency::{
    AttentionInputs, ShapeFacts, ShardAttention, ShardEngine, ShardLayer, ShardModel,
    layered_output_splits,
};

/// The widest pass that runs tensor-parallel: a chunk of a prompt, 256 rows (a verify pass is 64).
const MAX_TENSOR_WIDTH: usize = 256;

/// **One layer's attention shards on this card**, where the group splits attention by key heads
/// (slice S24-7b): its query heads' rows of the query projection and its key heads' rows of the key
/// and value projections, each plane's `offset` the address it lies at on this card — so planes the
/// window packed one after another are adjacent and a single-token step joins them into one
/// product, as a whole card joins the whole planes — and past a pair its query heads' steps of the
/// output projection.
#[derive(Clone, Copy, Debug)]
pub(super) struct AttentionShard {
    pub(super) query: Plane,
    pub(super) key: Plane,
    pub(super) value: Plane,
    /// Past a pair: the output projection's contraction over this card's heads' columns; a pair
    /// gathers the attended rows and projects them through the whole plane.
    pub(super) output: Option<Plane>,
}

/// One layer's shards on this card.
#[derive(Clone, Copy, Debug)]
struct LayerShard {
    /// The gate and up projections over this card's share of their rows.
    gate: Plane,
    gate_va: u64,
    up: Plane,
    up_va: u64,
    /// The down projection over the contraction that is this card's share of the feed-forward
    /// width: its packed steps of every row (or group).
    down: Plane,
    down_va: u64,
    /// This card's heads, where the group splits attention by key heads.
    attention: Option<AttentionShard>,
}

/// A card's share of a tensor-parallel model: everything a step needs beyond the replicated planes
/// the engine reads as it always did.
///
/// **Gemma 4's rank holds no shard here** (ADR-0049 amendment of 2026-12-06): its engine cut its planes at the load
/// (`Gemma4Engine::new` over its share), so its `layers` are empty and its exchanges are counted by `exchange_layers`;
/// its partials are its widest wave's rows (`gemma4_wave_rows` under the FP8 prompt: a pair's wide wave) of the
/// model's hidden width. The program is lent this state for
/// a step ([`Self::frame`] a wave).
pub(crate) struct TensorState {
    group: TensorRank,
    layers: Vec<LayerShard>,
    /// **The layers whose two exchanges the bank holds**: the Bielik plan's shards', or Gemma 4's layers.
    exchange_layers: usize,
    /// The values a row of a partial holds (the model's hidden width).
    row_values: usize,
    /// The bytes one exchange slot, partial or intermediate sum holds: the widest pass's rows of `row_values` in f32.
    slot_bytes: u64,
    partial_feed: MemoryBuffer,
    /// The rank tree's intermediate sums, one exchange wide each, for a group of more than two
    /// cards (`N − 2` of them); `None` for a pair, whose one add writes the residual.
    tree: Option<MemoryBuffer>,
    /// The rank tree's adds (ADR-0049 rule 2), the same on every card.
    adds: Arc<[TreeAdd]>,
    /// Two slots a sender, by its rank, each mapped into its sender.
    _received: ReceiveSlots,
    signals: ManuallyDrop<MemoryBuffer>,
    /// The step's addresses, once every card's answer is in.
    map: Option<Arc<ExchangeMap>>,
    /// **The addresses of a chained pass on the bank's second page** (ABI 44 group 41, a Gemma 4 group's chained
    /// greedy step): the bank holds [`CHAIN_PAGES`] pages of handoff signals, so a chained pass arms its own lane's page
    /// while the pass before it may still wait on the other's; `None` for a group that chains no pass (a remote rank).
    chain_map: Option<Arc<ExchangeMap>>,
    meeting: Option<Arc<TensorMeeting>>,
    /// The tensor-parallel steps this card ran, for an injected fault (`tp-fault`, S24-E).
    frames: u64,
    /// **The exchange algorithm of each pass width** (ADR-0049 S24-9), the one the host chose for
    /// every card of the group; one-shot until it has.
    exchange: ExchangeChoice,
    /// **The remote road** (ABI 25 group 27, ADR-0049 slice S24-13a), when a rank of the group runs
    /// in another plugin instance.
    remote: Option<crate::kernels::remote::RemoteSide>,
    /// **Whether the partials travel as BF16** (TF-P02-104): a Gemma 4 rank's share says so; the Bielik plan's groups
    /// exchange `f32` rows.
    bf16: bool,
    /// **This card's flag block** (`tenta_tensor_parallel::flags`) where every rank runs in this process: what its
    /// peers raise into and its exchanges wait on in the kernel, where the map finds every pair on the peer road.
    flag_block: Option<Arc<crate::kernels::group::FlagBlock>>,
    /// **This card's buffer of whole logits rows where a Gemma 4 group splits its head** (`gemma4::HeadSplit`): every
    /// rank of the process writes its rows of the head into it, mapped into each other card; `None` elsewhere.
    head_rows: Option<ManuallyDrop<MemoryBuffer>>,
}

/// **The handoff signals a dense card's bank holds**: one an exchange, two exchanges a layer (the
/// attention's — cut where the attention splits, slice S24-7b — and the feed-forward's), and past a
/// pair the two-shot all-gather's twin of each (ADR-0049 S24-9: exchange `e`'s is `2 · layers + e`).
/// The bank is cut and released over this count.
const fn bank_signals(layers: usize, gathers: bool) -> usize {
    layers * 2 * if gathers { 2 } else { 1 }
}

/// **The pages of handoff signals a dense card's bank holds** (ABI 44 group 41): one a chained lane, so a Gemma 4
/// group's chained pass arms its own page while the pass before it may still wait on the other's; every unchained
/// step arms page zero. The bank is allocated and released over every page.
const CHAIN_PAGES: usize = crate::kernels::whisper_runner::CHAIN_LANES;

/// The bytes one exchange slot, partial or intermediate sum holds: a 256-row pass of the hidden
/// width in f32.
const EXCHANGE_BYTES: usize = MAX_TENSOR_WIDTH * HIDDEN * 4;

impl Drop for TensorState {
    fn drop(&mut self) {
        // SAFETY: taken once, here, and never used again.
        crate::kernels::group::keep_mapped(unsafe { ManuallyDrop::take(&mut self.signals) });
        if let Some(rows) = self.head_rows.as_mut() {
            // SAFETY: taken once, here, and never used again.
            crate::kernels::group::keep_mapped(unsafe { ManuallyDrop::take(rows) });
        }
    }
}

/// What one step reads of the state, taken by value so the plan can be built through `&mut self`:
/// this card's shards and the step's exchange bookkeeping, which Gemma 4's engine shares
/// ([`GroupFrame`]).
pub(super) struct TensorStep {
    layers: Vec<LayerShard>,
    frame: GroupFrame,
}

impl TensorStep {
    /// This layer's attention shards, where the group splits attention by key heads.
    pub(super) fn attention_of(&self, index: usize) -> Option<AttentionShard> {
        self.layers.get(index).and_then(|layer| layer.attention)
    }
}

/// **The dense engine's runner publishes a step's segments as they are cut**, each held to the
/// argument blocks one pass holds.
impl SegmentRoad for super::super::qwen::DispatchRunner {
    fn admit(&self, block: usize, dispatches: usize, ranks: usize, width: usize) -> io::Result<()> {
        crate::kernels::group::admit_pass_blocks(block, dispatches, ranks, width)
    }

    fn publish(
        &mut self,
        plan: &[Dispatch],
        block: usize,
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<u64> {
        self.enqueue_linked(plan, block, gate, handoff, completion)
    }

    fn wait(&mut self, submitted: u64) -> io::Result<()> {
        self.wait_enqueued(submitted, Duration::from_secs(120))
    }
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **The dense model as the residency rule reads it, from the planes this engine reads**
/// (ADR-0049 slices S24-5 and S24-7b): each layer's gate, up and down projections and its query,
/// key, value and output projections, the arena's length and the layer count. The plugin holds the
/// window it cuts by to the one the host's ledger reads off the manifest before a byte is placed.
#[must_use]
pub(crate) fn shard_model(layers: &[LayerPlan], arena_bytes: u64, shape: ShapeFacts) -> ShardModel {
    ShardModel {
        engine: ShardEngine::Dense,
        arena_bytes,
        layers: layers
            .iter()
            .map(|layer| ShardLayer {
                ffn_gate: shard_tensor(&layer.gate),
                ffn_up: shard_tensor(&layer.up),
                ffn_down: shard_tensor(&layer.down),
                experts: 1,
                mixer: None,
                partial_mixer: false,
                shared: None,
                attention: Some(ShardAttention {
                    query: shard_tensor(&layer.query),
                    key: Some(shard_tensor(&layer.key)),
                    value: Some(shard_tensor(&layer.value)),
                    output: Some(shard_tensor(&layer.output)),
                    gate: None,
                }),
            })
            .collect(),
        shape,
    }
}

/// **The part of the arena rank `group` of a dense group holds**: its stage's `window` narrowed to
/// the residency rule's ranges — every replicated byte, its runs of each feed-forward plane and,
/// where the group's attention splits (`attention`, [`dense_cache_split`]), its runs of the
/// attention's planes.
///
/// # Errors
///
/// A feed-forward the group cannot split, or a plane the rule cannot cut into whole runs.
pub(crate) fn shard_window(
    window: &crate::kernels::tiers::StageWindow,
    layers: &[LayerPlan],
    shape: ShapeFacts,
    group: TensorRank,
    attention: bool,
) -> io::Result<crate::kernels::tiers::StageWindow> {
    let base: Vec<(u64, u64)> = window.ranges().collect();
    let ranges = shard_model(layers, window.arena, shape)
        .rank_ranges(&base, group.rank(), group.ranks(), attention)
        .map_err(|error| refused(error.to_string()))?;
    window.narrowed(&ranges)
}

/// The refusal of [`admit_packed_shards`] asked of a split attention over a shape of layer kinds (Gemma 4), whose
/// output columns are each layer's own cut's, never the model-wide key-head shares it reads.
pub(crate) const LAYER_KINDS_PACKED_REFUSED: &str =
    "a dense rank's packed shards asked of a split attention over a shape of layer kinds";

/// **Refuses a rank's window whose contraction shards would not be one packed run each**, before a
/// weight byte is placed: every down projection's runs of the rank's steps — and, where the group's
/// attention splits past a pair, every output projection's — must follow one another in the
/// window, which is what `tensor_prepare` reads them as. The window packs its kept ranges in arena
/// order and the arena reserves one span across the card and host pieces (`SplitArena`), so this
/// holds by construction; the check turns a defect into a refusal at the cut rather than after the
/// load.
///
/// # Errors
///
/// A feed-forward the group cannot split, or a share the window does not hold packed.
pub(crate) fn admit_packed_shards(
    window: &crate::kernels::tiers::StageWindow,
    layers: &[LayerPlan],
    shape: ShapeFacts,
    group: TensorRank,
    attention: bool,
) -> io::Result<()> {
    if attention && shape.layer_kinds.is_some() {
        // the model-wide key-head shares below describe no layer of a shape of layer kinds: its output columns are
        // each layer's own cut's
        return Err(refused(LAYER_KINDS_PACKED_REFUSED));
    }
    let model = shard_model(layers, window.arena, shape);
    let output_steps = if attention && layered_output_splits(&shape, group.ranks()) {
        let share = key_head_shares(shape.query_heads, shape.kv_heads, group.ranks())
            .map_err(|error| refused(error.to_string()))?
            .into_iter()
            .nth(group.rank())
            .ok_or_else(|| refused("a key-head share past the group"))?;
        let columns = share.query.start * shape.head_dim..share.query.end * shape.head_dim;
        Some(columns.start / BLOCK_COLUMNS..columns.end / BLOCK_COLUMNS)
    } else {
        None
    };
    for (index, (layer, shard)) in layers.iter().zip(&model.layers).enumerate() {
        let rows = model
            .feed_forward_rows(shard, group.rank(), group.ranks())
            .map_err(|error| refused(error.to_string()))?;
        let mut contractions = vec![(
            "down",
            shard_tensor(&layer.down)
                .step_runs(&(rows.start / BLOCK_COLUMNS..rows.end / BLOCK_COLUMNS))
                .map_err(|error| refused(error.to_string()))?,
        )];
        if let Some(steps) = output_steps.as_ref() {
            contractions.push((
                "output",
                shard_tensor(&layer.output)
                    .step_runs(steps)
                    .map_err(|error| refused(error.to_string()))?,
            ));
        }
        for (name, runs) in contractions {
            let mut at = None;
            for (from, to) in runs {
                let local = window.local(from, to - from);
                if local.is_none() || at.is_some_and(|next| local != Some(next)) {
                    return Err(refused(format!(
                        "rank {} of {}: layer {index}'s {name} projection is not one packed run of \
                         its window",
                        group.rank(),
                        group.ranks()
                    )));
                }
                at = local.map(|start| start + (to - from));
            }
        }
    }
    Ok(())
}

/// **The shape facts the residency rule reads of the dense engine's model**: thirty-two query heads
/// of a hundred and twenty-eight over eight key heads (`HIDDEN` and `KV_ELEMENTS`, which the engine
/// admits a model against), `layers` of them, no recurrence, and the shape's `layer_kinds` (ABI 75). A shape that
/// names two attention kinds (Gemma 4) is cut layer by layer (`residency::layer_attention_split`, ADR-0049 amendment of
/// 2026-12-06), never by these figures: a Gemma 4 rank's facts are its own shape's, read where its engine is built. The
/// four callers that build the Bielik plan's one-kind geometry pass `None`.
#[must_use]
pub(crate) const fn dense_facts(
    layers: usize,
    query_heads: usize,
    layer_kinds: Option<tenta_core_types::KvLayout>,
) -> ShapeFacts {
    ShapeFacts {
        layer_kinds,
        engine: ShardEngine::Dense,
        layers,
        query_heads,
        kv_heads: KV_ELEMENTS / DENSE_HEAD_DIM,
        head_dim: DENSE_HEAD_DIM,
        recurrence: None,
    }
}

/// **Whether a dense card of a tensor-parallel group of `ranks` splits its attention by key heads**
/// (ADR-0049 slice S24-7b), as the cut decides it: over a half-precision cache (`narrow` false),
/// with nothing keeping it whole,
/// for a group no wider than the key heads (wider is the grid's, S24-8) whose every card's share
/// has its programs ([`DenseHeads::programs`]). The plugin cuts the window and the engine its cache
/// by this, and both are held to the residency rule the host charged
/// ([`admit_dense_attention_residency`]).
#[must_use]
pub(crate) fn dense_cache_split(facts: &ShapeFacts, ranks: usize, narrow: bool) -> bool {
    let inputs = AttentionInputs::of_cache(narrow, false);
    if ranks < 2
        || inputs.narrow_cache
        || inputs.replicated
        || inputs.vector_attention
        || inputs.one_kv_head
        || facts.head_dim != DENSE_HEAD_DIM
        || facts.query_heads != facts.kv_heads * DENSE_GROUP
    {
        return false;
    }
    key_head_shares(facts.query_heads, facts.kv_heads, ranks).is_ok_and(|shares| {
        shares
            .iter()
            .all(|share| DenseHeads::of_share(share).programs().is_some())
    })
}

/// **The widest cache row any card of a dense group of `ranks` holds** (key and value elements a
/// position): every key head where the group does not split its attention (`split`, or one card),
/// the largest share's otherwise. What a group's one budget range is priced by, so every rank cuts
/// the same table.
///
/// # Errors
///
/// A split the partition core refuses.
pub(crate) fn dense_widest_row(facts: &ShapeFacts, ranks: usize, split: bool) -> io::Result<usize> {
    if !split || ranks < 2 {
        return Ok(DenseHeads::WHOLE.kv_elements());
    }
    Ok(key_head_shares(facts.query_heads, facts.kv_heads, ranks)
        .map_err(|error| refused(error.to_string()))?
        .iter()
        .map(|share| DenseHeads::of_share(share).kv_elements())
        .max()
        .unwrap_or(0))
}

/// **The heads rank `group` attends**, as the cut cuts its cache: its share of the key heads where
/// the group splits attention (`split`), every head otherwise.
///
/// # Errors
///
/// A split the partition core refuses (the cut admitted it first, so a defect).
pub(crate) fn dense_heads(
    facts: &ShapeFacts,
    group: Option<TensorRank>,
    split: bool,
) -> io::Result<DenseHeads> {
    match group.filter(|_| split) {
        Some(group) => key_head_shares(facts.query_heads, facts.kv_heads, group.ranks())
            .map_err(|error| refused(error.to_string()))?
            .get(group.rank())
            .map(DenseHeads::of_share)
            .ok_or_else(|| refused("a key-head share past the group")),
        None => Ok(DenseHeads::WHOLE),
    }
}

/// **Refuses a dense card whose cut splits its attention otherwise than the residency rule the host
/// charged it by** (the hybrid engine's `admit_attention_residency`, slice S24-7b): the rule over
/// the same shape, cache and diagnostics must split exactly where the cut does, and name for this
/// rank the key heads its cache row holds — the row the host's block (`tensor_block_bytes`) and the
/// emulated reserve read.
///
/// # Errors
///
/// The two decisions disagreeing, by name.
pub(crate) fn admit_dense_attention_residency(
    facts: &ShapeFacts,
    group: TensorRank,
    narrow: bool,
    split: bool,
    held: DenseHeads,
) -> io::Result<()> {
    let inputs = AttentionInputs::of_cache(narrow, false);
    let ranks = group.ranks();
    let charged = tenta_tensor_parallel::residency::attention_splits(facts, ranks, inputs);
    if charged != split {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "a dense group of {ranks} cards: the cut {} its attention by key heads and the \
                 residency rule the host charged {}",
                if split { "splits" } else { "keeps whole" },
                if charged {
                    "splits it"
                } else {
                    "keeps it whole"
                }
            ),
        ));
    }
    let ruled = tenta_tensor_parallel::residency::cache_key_heads(facts, ranks, inputs)
        .get(group.rank())
        .copied();
    if ruled != Some(held.key_heads) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "rank {} of {ranks} caches {} key heads and the residency rule the host sized its \
                 pool by names {ruled:?}: a card holds the cache row its ledger counted",
                group.rank(),
                held.key_heads
            ),
        ));
    }
    Ok(())
}

impl NativePrefillEngine {
    /// **Refuses a pass of `width` rows that would not run tensor-parallel on a card that holds its
    /// shards alone** (`sharded`, ADR-0049 slice S24-5): such a pass runs the whole plan and would
    /// read the rows and steps of the feed-forward another rank holds. Asked before a token is
    /// uploaded; a card that holds the whole model is not asked anything.
    ///
    /// # Errors
    ///
    /// Refused, as a refusal before anything moved, when the card holds its shards alone and the
    /// pass would run the ordinary plan.
    pub(super) fn admit_sharded_pass(&self, width: usize) -> io::Result<()> {
        let tensor_parallel = self
            .tensor
            .as_ref()
            .is_some_and(|state| state.map.is_some() && state.meeting.is_some())
            && width <= MAX_TENSOR_WIDTH
            && self.pass_mode.is_none();
        if self.sharded && !tensor_parallel {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this card holds its shards of the feed-forward alone and this pass would not run \
                 tensor-parallel",
            ));
        }
        Ok(())
    }

    /// **Cuts this card's shards and buffers for tensor-parallel passes** and answers the
    /// addresses the other cards need. `rank` is this card's place in the group; `cards` are every
    /// card of the group in rank order, this card's own at `rank`.
    ///
    /// The cut narrowed this card's arena to its rank's window (ADR-0049 slice S24-5,
    /// [`shard_window`]): its share of each gate and up projection ([`ShardModel::feed_forward_rows`],
    /// rule 1) is one run of it, and the down projection's matching contraction steps are its runs
    /// packed one after another — the plane a product over those steps reads. Both are answered as
    /// addresses of the arena; nothing is copied.
    ///
    /// # Errors
    ///
    /// Refused when no model is resident, the engine is a pipeline stage or holds the whole model,
    /// a plane carries a scale plane or blocks of another width, does not divide into a share a
    /// card, or the arena does not hold a share whole and packed.
    pub fn tensor_prepare(
        &mut self,
        rank: usize,
        cards: &[&crate::submit::NativeContext],
    ) -> io::Result<TensorPeer> {
        self.tensor_prepare_in(rank, &GroupCards::local(cards))
    }

    /// [`Self::tensor_prepare`] over a group whose ranks may run in other plugin instances (ABI 25
    /// group 27, ADR-0049 slice S24-13a): a remote rank's slots and signals are stood in for by the
    /// member link's host-memory regions.
    pub(crate) fn tensor_prepare_in(
        &mut self,
        rank: usize,
        cards: &GroupCards<'_>,
    ) -> io::Result<TensorPeer> {
        let group = TensorRank::new(rank, cards.len())?;
        admit_cards(self.runner.context(), group, cards)?;
        if self
            .stage
            .as_ref()
            .is_some_and(|port| !(port.first() && port.last()))
        {
            return Err(refused("a pipeline stage does not run tensor-parallel"));
        }
        if !self.sharded {
            return Err(refused(
                "a dense rank of a tensor-parallel group is cut with its shards alone",
            ));
        }
        if matches!(self.program, ProgramPart::Gemma4(_)) {
            return self.tensor_prepare_gemma4(group, cards);
        }
        let layers = self
            .program
            .bielik()?
            .resident
            .as_ref()
            .ok_or_else(|| refused("no model is resident in this engine"))?
            .layers
            .clone();
        let tiers = self.program.weights().tiers();
        let window = tiers
            .window()
            .ok_or_else(|| refused("a sharded card holds a window of the arena"))?;
        let facts = dense_facts(layers.len(), self.query_heads, None);
        let model = shard_model(&layers, window.arena, facts);
        // **This card's heads** (slice S24-7b): the cut chose them with its cache; a share of the
        // key heads is cut out of the attention's planes below, the whole model reads them whole
        let heads = self.heads;
        let output_splits = !heads.whole() && layered_output_splits(&facts, group.ranks());
        let residency =
            |error: tenta_tensor_parallel::TensorParallelError| refused(error.to_string());
        // **A shard is an address of the arena**: a row share is one run of it, a contraction
        // share its runs packed one after another. Refused, by name, when the arena does not hold
        // the run whole or the runs are not packed together: the cut narrowed it by the same rule,
        // so that is a defect, not a model.
        let rows_of = |plane: &Plane, share: &std::ops::Range<usize>| -> io::Result<(Plane, u64)> {
            let row_major = plane.group_shift == 0;
            if !row_major && plane.groups * 32 != plane.rows {
                return Err(refused("a row-split plane holds no padding rows"));
            }
            let run = if row_major {
                row_run_row_major
            } else {
                row_run
            };
            let (start, length) = run(
                plane.rows,
                plane.columns,
                plane.block_bytes,
                share.start,
                share.len(),
            )?;
            let offset = plane.offset + start as u64;
            let rows = share.len();
            let kept = Plane {
                offset,
                rows,
                groups: rows.div_ceil(32),
                bytes: length,
                ..*plane
            };
            Ok((kept, tiers.run_address(offset, length as u64)?))
        };
        let contraction = |plane: &Plane,
                           steps: std::ops::Range<usize>|
         -> io::Result<(Plane, u64)> {
            let runs = shard_tensor(plane).step_runs(&steps).map_err(residency)?;
            let first = runs
                .first()
                .ok_or_else(|| refused("a contraction share of no runs"))?;
            let start = tiers.run_address(first.0, first.1 - first.0)?;
            let mut packed = start;
            for (from, to) in &runs {
                if tiers.run_address(*from, to - from)? != packed {
                    return Err(refused(format!(
                        "steps {steps:?} of the plane at {} are not one packed run on this card",
                        plane.offset
                    )));
                }
                packed += to - from;
            }
            let kept = usize::try_from(packed - start)
                .map_err(|_| refused("a contraction share past a word"))?;
            Ok((
                Plane {
                    columns: steps.len() * BLOCK_COLUMNS,
                    bytes: kept,
                    ..*plane
                },
                start,
            ))
        };
        let mut cut = Vec::with_capacity(layers.len());
        for (layer, shard) in layers.iter().zip(&model.layers) {
            for plane in [&layer.gate, &layer.up, &layer.down] {
                if plane.scales != 0 || plane.kind.block_columns() != BLOCK_COLUMNS {
                    return Err(refused(
                        "a tensor-parallel feed-forward plane has 256-column blocks and no scale \
                         plane of its own",
                    ));
                }
            }
            // Every layer's share of the feed-forward width: its rows of the gate and up products
            // and the same columns, whole steps, of the down product's contraction.
            let share = model
                .feed_forward_rows(shard, group.rank(), group.ranks())
                .map_err(residency)?;
            let (gate, gate_va) = rows_of(&layer.gate, &share)?;
            let (up, up_va) = rows_of(&layer.up, &share)?;
            let (down, down_va) = contraction(
                &layer.down,
                share.start / BLOCK_COLUMNS..share.end / BLOCK_COLUMNS,
            )?;
            // **The attention's shards** (slice S24-7b): this card's query heads' rows of the query
            // projection and its key heads' rows of the key and value projections, as planes at
            // the addresses they lie at here, and past a pair its heads' steps of the output
            // projection; a pair projects its gathered rows through the whole plane, held whole
            let attention = if heads.whole() {
                None
            } else {
                for plane in [&layer.query, &layer.key, &layer.value, &layer.output] {
                    if plane.scales != 0 || plane.kind.block_columns() != BLOCK_COLUMNS {
                        return Err(refused(
                            "a tensor-parallel attention plane has 256-column blocks and no scale \
                             plane of its own",
                        ));
                    }
                }
                let at_address = |(plane, va): (Plane, u64)| Plane {
                    offset: va,
                    ..plane
                };
                let queries = heads.first_query() * DENSE_HEAD_DIM
                    ..heads.first_query() * DENSE_HEAD_DIM + heads.query_width();
                let keys = heads.first_key * DENSE_HEAD_DIM
                    ..heads.first_key * DENSE_HEAD_DIM + heads.kv_elements();
                let output = if output_splits {
                    Some(at_address(contraction(
                        &layer.output,
                        queries.start / BLOCK_COLUMNS..queries.end / BLOCK_COLUMNS,
                    )?))
                } else {
                    // held whole: refused here, by name, if the window cut it
                    tiers.run_address(layer.output.offset, layer.output.bytes as u64)?;
                    None
                };
                Some(AttentionShard {
                    query: at_address(rows_of(&layer.query, &queries)?),
                    key: at_address(rows_of(&layer.key, &keys)?),
                    value: at_address(rows_of(&layer.value, &keys)?),
                    output,
                })
            };
            cut.push(LayerShard {
                gate,
                gate_va,
                up,
                up_va,
                down,
                down_va,
                attention,
            });
        }
        self.tensor = Some(self.open_group_state(
            group,
            cards,
            cut,
            (layers.len(), HIDDEN, EXCHANGE_BYTES as u64),
        )?);
        Ok(self.tensor_answer())
    }

    /// **A Gemma 4 rank's group state** ([`Self::tensor_prepare_in`]): its engine cut its own planes at the load, so
    /// it holds no shard here; its bank holds two exchanges a layer of the program, and a slot a wave of the hidden
    /// width.
    fn tensor_prepare_gemma4(
        &mut self,
        group: TensorRank,
        cards: &GroupCards<'_>,
    ) -> io::Result<TensorPeer> {
        let (layers, hidden, bf16, head) = match &self.program {
            ProgramPart::Gemma4(part) => {
                let block = part
                    .metadata
                    .gemma4
                    .as_ref()
                    .ok_or_else(|| refused("a Gemma 4 program with no Gemma 4 block"))?;
                if part
                    .engine
                    .as_ref()
                    .is_none_or(|engine| engine.ranks() != group.ranks())
                {
                    return Err(refused(
                        "a Gemma 4 rank of a tensor group is an engine cut over its share of that group",
                    ));
                }
                // the bank's two exchanges a layer are the program's layers' (the review of `1dbd20c85`, L4)
                if part
                    .engine
                    .as_ref()
                    .is_some_and(|engine| engine.layers() != block.layers.len())
                {
                    return Err(refused(
                        "a Gemma 4 rank whose program runs another count of layers than its block names",
                    ));
                }
                (
                    part.engine
                        .as_ref()
                        .map_or(block.layers.len(), |engine| engine.exchange_layers()),
                    block.hidden as usize,
                    part.share.as_ref().is_some_and(|share| share.bf16),
                    // (the rows of the head each rank computes, and the vocabulary: a group with a rank in another
                    // instance keeps its head whole)
                    part.engine
                        .as_ref()
                        .and_then(crate::kernels::gemma4::Gemma4Engine::head_shares)
                        .filter(|_| !cards.any_remote())
                        .map(|shares| (shares, block.vocabulary as usize)),
                )
            }
            ProgramPart::Bielik(_) | ProgramPart::Vox(_) => {
                return Err(refused("no Gemma 4 program is resident"));
            }
        };
        let slot_bytes = crate::kernels::gemma4::gemma4_exchange_slot_bytes(hidden, group.ranks());
        // (a split head's exchange is the bank's one past the layers')
        let mut state = self.open_group_state(
            group,
            cards,
            Vec::new(),
            (layers + usize::from(head.is_some()), hidden, slot_bytes),
        )?;
        state.bf16 = bf16;
        if let Some((_, vocabulary)) = head.as_ref() {
            let context = self.runner.context().clone();
            let rows = ManuallyDrop::new(MemoryBuffer::allocate(
                &context,
                (crate::kernels::gemma4::GEMMA4_HEAD_SPLIT_ROWS * vocabulary * 4) as u64,
                MemoryKind::DeviceData,
            )?);
            for card in crate::kernels::group::other_cards(&context, group, cards) {
                crate::kernels::group::map_into_card(&rows, &context, card)?;
            }
            state.head_rows = Some(rows);
        }
        // **what the state holds on the card is no more than the placement priced** (the review of `eb021eace`, L2):
        // the partial, the rank tree's sums and the receive slots in the card's memory, read off the buffers
        // themselves (a slot on the host road holds less, never more)
        let charge = |buffer: &MemoryBuffer| super::CHARGE.charged(buffer.size() as u64);
        let held = charge(&state.partial_feed)
            + state.tree.as_ref().map_or(0, charge)
            + crate::kernels::gemma4::group_flag_charge(
                state.flag_block.as_ref().map(|block| block.device_bytes()),
            )
            + state._received.card_bytes()
            + state.head_rows.as_ref().map_or(0, |rows| charge(rows));
        let priced = crate::kernels::gemma4::gemma4_group_state_bytes(hidden, group.ranks())
            + head.as_ref().map_or(0, |(_, vocabulary)| {
                crate::kernels::gemma4::gemma4_head_buffer_bytes(*vocabulary)
            });
        if held > priced {
            return Err(refused(format!(
                "a Gemma 4 rank's group state holds {held} bytes on its card past the {priced} its placement priced"
            )));
        }
        self.tensor = Some(state);
        Ok(self.tensor_answer())
    }

    /// The addresses this card answers the others once its group state is open.
    fn tensor_answer(&self) -> TensorPeer {
        let state = self
            .tensor
            .as_ref()
            .expect("the group state was just opened");
        TensorPeer {
            rank: state.group.rank(),
            signals: state.signals.va(),
            received: state._received.addresses(),
            roads: state._received.roads(),
            logits: state.head_rows.as_ref().map_or(0, |rows| rows.va()),
            flags: state.flag_block.as_ref().map_or(0, |block| block.va()),
        }
    }

    /// **The group state both programs open**: the partial, the rank tree's scratch, the receive slots and the
    /// handoff bank, `(layers, row values, slot bytes)` its figures, and a member's remote road.
    fn open_group_state(
        &mut self,
        group: TensorRank,
        cards: &GroupCards<'_>,
        cut: Vec<LayerShard>,
        (exchange_layers, row_values, slot_bytes): (usize, usize, u64),
    ) -> io::Result<TensorState> {
        let residency =
            |error: tenta_tensor_parallel::TensorParallelError| refused(error.to_string());
        let context = self.runner.context().clone();
        let exchange_bytes = slot_bytes;
        let partial_feed =
            MemoryBuffer::allocate(&context, exchange_bytes, MemoryKind::DeviceData)?;
        // the rank tree's intermediate sums, a group past the pair's alone
        let adds: Arc<[TreeAdd]> = rank_tree_adds(group.ranks()).map_err(residency)?.into();
        let tree = match group.ranks() {
            2 => None,
            ranks => Some(MemoryBuffer::allocate(
                &context,
                exchange_bytes * (ranks as u64 - 2),
                MemoryKind::DeviceData,
            )?),
        };
        let received = ReceiveSlots::open(&context, group, cards, exchange_bytes)?;
        let signals = signal_bank(
            &context,
            CHAIN_PAGES * bank_signals(exchange_layers, group.pair_peer().is_none()),
            group,
            cards,
        )?;
        // **The remote road** (ABI 25): an outbox a remote rank and its proxy bank
        let remote = match cards.link() {
            Some(link) if cards.any_remote() => Some(crate::kernels::remote::RemoteSide::cut(
                link,
                group.rank(),
                exchange_bytes,
                None,
                bank_signals(exchange_layers, group.pair_peer().is_none()),
            )?),
            _ => None,
        };
        // **the in-kernel handoff's block** (`tenta_tensor_parallel::flags`): a group whose ranks all run here
        let flag_block = if cards.any_remote() {
            None
        } else {
            Some(Arc::new(crate::kernels::group::FlagBlock::open(
                &context, group, cards,
            )?))
        };
        Ok(TensorState {
            group,
            layers: cut,
            exchange_layers,
            row_values,
            slot_bytes,
            partial_feed,
            tree,
            adds,
            _received: received,
            signals,
            map: None,
            chain_map: None,
            meeting: None,
            frames: 0,
            exchange: ExchangeChoice::unmeasured(group.ranks()),
            remote,
            bf16: false,
            flag_block,
            head_rows: None,
        })
    }

    /// **Connects this card to the others** with the addresses every card answered from
    /// [`Self::tensor_prepare`] (in rank order, this card's own included), and the barrier every
    /// card meets at before a step publishes: a card arms its handoff signals, then meets the
    /// others, so no gate reads a signal the step has not armed.
    ///
    /// # Errors
    ///
    /// Refused when [`Self::tensor_prepare`] has not run, or the answers are not one a rank of
    /// this card's group, or the meeting is not of the group's cards.
    pub fn tensor_connect(
        &mut self,
        peers: &[TensorPeer],
        meeting: Arc<TensorMeeting>,
    ) -> io::Result<()> {
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused("tensor_prepare has not run on this engine"))?;
        if meeting.parties() != state.group.ranks() {
            return Err(refused("a meeting of another number of cards"));
        }
        // a rank in another plugin instance is this card's view of it (ABI 25)
        let overlaid;
        let peers = match state.remote.as_ref() {
            Some(remote) => {
                overlaid = remote.overlay(peers);
                overlaid.as_slice()
            }
            None => peers,
        };
        let count = bank_signals(state.exchange_layers, state.group.pair_peer().is_none());
        state.map = Some(Arc::new(ExchangeMap::of(state.group, peers, count)?));
        // the peers' blocks into this card's table, which the handoff raises into and reads their records from
        if let (Some(block), Some(road)) = (
            state.flag_block.as_ref(),
            state.map.as_ref().and_then(|map| map.flags()),
        ) {
            block.set_peers(road);
        }
        // **a chained pass's addresses on the bank's second page** (ABI 44 group 41): every card's answer with its
        // bank one page on, the same slots; a group with a remote rank chains nothing
        state.chain_map = match state.remote {
            Some(_) => None,
            None => {
                let page = (count * SIGNAL_STRIDE) as u64;
                let shifted: Vec<TensorPeer> = peers
                    .iter()
                    .map(|peer| TensorPeer {
                        signals: peer.signals + page,
                        // the same flag block: a lane is published on the card's one queue, in the order the plain
                        // passes are, so one count runs over both (`tenta_tensor_parallel::flags`)
                        ..peer.clone()
                    })
                    .collect();
                Some(Arc::new(ExchangeMap::of(state.group, &shifted, count)?))
            }
        };
        state.meeting = Some(meeting);
        // **a split head's share** (`gemma4::HeadSplit`): this card's buffer of whole rows and every peer's, in rank order
        let split = match state.head_rows.as_ref() {
            Some(rows) => {
                let peers: Vec<u64> = state.group.peers().map(|peer| peers[peer].logits).collect();
                if peers.contains(&0) {
                    return Err(refused(
                        "a Gemma 4 group whose ranks do not all split the head",
                    ));
                }
                Some((state.group.rank(), rows.va(), peers))
            }
            None => None,
        };
        if let Some((rank, own, peers)) = split {
            let ProgramPart::Gemma4(part) = &mut self.program else {
                return Err(refused("a split head of no Gemma 4 program"));
            };
            let engine = part
                .engine
                .as_mut()
                .ok_or_else(|| refused("a split head of no Gemma 4 engine"))?;
            let rows = engine
                .head_shares()
                .and_then(|shares| shares.get(rank).cloned())
                .ok_or_else(|| refused("a Gemma 4 rank with no share of the head"))?;
            engine.set_head_split(crate::kernels::gemma4::HeadSplit { rows, own, peers })?;
        }
        Ok(())
    }

    /// **The startup measurement's view of this card** (ADR-0049 slice S24-9): its runner, bank,
    /// addresses, meeting, partial and tree scratch, once the group is connected.
    fn probe_card(&mut self) -> io::Result<crate::kernels::group::ProbeCard<'_>> {
        let runner = &mut self.runner;
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused("tensor_prepare has not run on this engine"))?;
        let (Some(map), Some(meeting)) = (state.map.as_deref(), state.meeting.as_deref()) else {
            return Err(refused("a probe of a group that is not connected"));
        };
        let layers = state.exchange_layers;
        Ok(crate::kernels::group::ProbeCard {
            runner,
            signals: &mut state.signals,
            map,
            meeting,
            partial: state.partial_feed.va(),
            tree: state.tree.as_ref().map_or(0, MemoryBuffer::va),
            stride: state.slot_bytes,
            adds: &state.adds,
            exchanges: layers * 2,
            gathers: state.group.pair_peer().is_none().then_some(layers * 2),
            slot_bytes: state.slot_bytes,
            // a member's all-reduces cross to its remote ranks (ABI 25, ADR-0049 slice S24-13b)
            remote: state
                .remote
                .as_ref()
                .map(|remote| remote.cuts(state.group.rank())),
        })
    }

    /// **The rows of the widest pass this card runs tensor-parallel**: what the startup
    /// measurement times a prompt chunk's exchange at (ADR-0049 S24-9).
    #[must_use]
    pub fn tensor_widest_rows(&self) -> usize {
        MAX_TENSOR_WIDTH
    }

    /// **`rounds` all-reduces of `rows` rows by `algorithm`, timed on this card** (ADR-0049 S24-9,
    /// the startup measurement): every card of the group calls it alike. `None` when two-shot
    /// cannot cut the width.
    ///
    /// # Errors
    ///
    /// A group that is not connected, a width past the slots, a broken meeting, the device's own
    /// failure.
    pub fn tensor_probe_exchange(
        &mut self,
        rows: usize,
        algorithm: ExchangeAlgorithm,
        rounds: usize,
    ) -> io::Result<Option<Duration>> {
        let values = rows * self.tensor_row_bytes() / 4;
        self.probe_card()?
            .time_all_reduces(values, algorithm, rounds)
    }

    /// **A timed ping-pong of `rows` rows between ranks `pair`** (ADR-0049 S24-9, the startup link
    /// measurement): every card of the group calls it alike; the pair's first rank answers the
    /// bytes a hop carried and the time.
    ///
    /// # Errors
    ///
    /// As [`Self::tensor_probe_exchange`], or ranks that are not two of the group.
    pub fn tensor_probe_round_trips(
        &mut self,
        pair: (usize, usize),
        rows: usize,
        trips: usize,
        meeting: Option<&TensorMeeting>,
    ) -> io::Result<Option<(usize, Duration)>> {
        let bytes = rows * self.tensor_row_bytes();
        let mut card = self.probe_card()?;
        // **A member's cards meet alone for a pair of its own** (ADR-0049 slice S24-13b): no
        // remote rank takes part in it
        if let Some(meeting) = meeting {
            card.meeting = meeting;
        }
        Ok(card
            .time_round_trips(pair, bytes, trips)?
            .map(|time| (bytes, time)))
    }

    /// **Whether two-shot can cut a pass of `rows` rows on this card's group** (S24-9 review L5):
    /// what the startup line's choice is narrowed by, so it names what runs.
    #[must_use]
    pub fn tensor_two_shot_cuts(&self, rows: usize) -> bool {
        self.tensor.as_ref().is_some_and(|state| {
            state.group.pair_peer().is_none()
                && TwoShot::of(state.group, rows * state.row_values).is_ok_and(|two| two.is_some())
        })
    }

    /// **Whether this card's group sends its partials compressed**: never — the dense engine's
    /// exchange is `f32` for every group (the E4M3 exchange is the hybrid engine's, S19 and S24-9),
    /// which the composition's exchange precision answers (ABI 24 group 26).
    #[must_use]
    pub const fn tensor_exchange_compressed(&self) -> bool {
        false
    }

    /// **Whether this card's group sends its partials as BF16** (TF-P02-104): a Gemma 4 rank under the group default;
    /// the Bielik plan's groups exchange `f32` rows.
    pub fn tensor_exchange_bf16(&self) -> bool {
        self.tensor.as_ref().is_some_and(|state| state.bf16)
    }

    /// **Sets the exchange algorithm of each pass width** the host chose for every card of the
    /// group (ADR-0049 S24-9).
    ///
    /// # Errors
    ///
    /// Refused for a choice made for another group size, or before `tensor_prepare`.
    pub fn tensor_set_exchange(&mut self, choice: ExchangeChoice) -> io::Result<()> {
        let state = self
            .tensor
            .as_mut()
            .ok_or_else(|| refused("tensor_prepare has not run on this engine"))?;
        if choice.ranks() != state.group.ranks() {
            return Err(refused(format!(
                "an exchange chosen for {} cards on a group of {}",
                choice.ranks(),
                state.group.ranks()
            )));
        }
        state.exchange = choice;
        Ok(())
    }

    /// **The group's fence by name where this card's in-kernel handoff left a failure record**
    /// (`tenta_tensor_parallel::flags`), read once a pass that was not waited by its frame (a chained one) completed;
    /// `None` without a record or a block.
    pub(crate) fn tensor_flag_refusal(&self) -> Option<io::Error> {
        let state = self.tensor.as_ref()?;
        state
            .flag_block
            .as_ref()?
            .refusal(state.group.rank())
            .map(io::Error::other)
    }

    /// **Breaks this card's meeting with the others and releases the signals they wait on**, so
    /// that a card that failed a step does not leave another's queue stopped at a gate for good.
    pub fn tensor_break_up(&mut self) {
        if let Some(state) = self.tensor.as_mut() {
            // every page of the bank, a chained pass's included (ABI 44 group 41)
            crate::kernels::group::release_bank(
                &mut state.signals,
                CHAIN_PAGES
                    * bank_signals(state.exchange_layers, state.group.pair_peer().is_none()),
                state.meeting.as_deref(),
            );
            // every peer's in-kernel wait on this card ends on its record (`tenta_tensor_parallel::flags`)
            if let Some(block) = state.flag_block.as_ref() {
                block.break_up(state.group.rank());
            }
            // a member releases every remote peer too (ABI 25)
            if let Some(remote) = state.remote.as_ref() {
                remote.link.release(&format!(
                    "rank {} of the tensor-parallel group failed a word",
                    state.group.rank()
                ));
            }
        }
    }

    /// **The bytes one row of a partial takes** (`f32` of the hidden width, Gemma 4's its model's): what a startup ping
    /// of a pair across plugin instances carries a row (ABI 25).
    pub(crate) fn tensor_row_bytes(&self) -> usize {
        self.tensor
            .as_ref()
            .map_or(HIDDEN, |state| state.row_values)
            * 4
    }

    /// This card's rank in a tensor-parallel group, if it is in one.
    pub(crate) fn tensor_rank(&self) -> Option<usize> {
        self.tensor.as_ref().map(|state| state.group.rank())
    }

    /// **This card's bank of handoff signals' first signal** (ABI 25), `None` before the group is
    /// prepared.
    pub(crate) fn tensor_bank(&self) -> Option<u64> {
        self.tensor.as_ref().map(|state| state.signals.va())
    }

    /// **How this card lays its attention out** (ADR-0049 slice S24-7b), for the startup line: the
    /// key heads it caches where its cut split the attention by them, or why the attention stays
    /// whole on every card of a group of `ranks` (the residency rule's reason, by name).
    ///
    /// # Errors
    ///
    /// The reason the attention is whole, as an error so a group's layouts collect into one.
    pub fn attention_layout(&self, ranks: usize) -> Result<(usize, usize), &'static str> {
        // **a Gemma 4 program's layers are of its own kinds**, which no figure of the Bielik plan's one-kind geometry
        // below describes (ADR-0049 amendment of 2026-12-06): a rank answers the key heads its own shape caches of its
        // widest kind (each layer cut by its own rule, `gemma4_rank_shape`), one card the layered cut's name
        if let ProgramPart::Gemma4(part) = &self.program {
            return match &part.share {
                // a group cut in sequence slices (E2B's pair, ADR-0049 amendment of 2026-12-12) holds its key-head
                // group's heads over one slice of every block; a group that cuts its kinds differently (the 12B's pair)
                // answers its widest kind's cut, as the placement answers it (`gemma4_tensor_placement`,
                // `gemma4_widest_place`)
                Some(share) => match (
                    crate::kernels::gemma4::gemma4_rank_shape(
                        &part.metadata.shape,
                        share.rank,
                        share.ranks,
                    ),
                    crate::kernels::gemma4::gemma4_widest_place(
                        &part.metadata.shape,
                        share.rank,
                        share.ranks,
                    ),
                ) {
                    (Ok(shape), Ok(widest)) => Ok((shape.kv_heads, widest.slices)),
                    _ => Err("gemma4-rank-refused"),
                },
                None => Err("gemma4-layers-own-cut"),
            };
        }
        if !self.heads.whole() {
            // the dense engine has no grid: one slice
            return Ok((self.heads.key_heads, 1));
        }
        let narrow = self.cache.keeps_attention_whole();
        match tenta_tensor_parallel::residency::attention_split(
            &dense_facts(self.resident_layers(), self.query_heads, None),
            ranks,
            AttentionInputs::of_cache(narrow, self.cache.fp8_keys),
        ) {
            tenta_tensor_parallel::residency::AttentionSplit::Whole(why) => Err(why.reason()),
            tenta_tensor_parallel::residency::AttentionSplit::KeyHeads(_)
            | tenta_tensor_parallel::residency::AttentionSplit::Grid(_) => Err("dense-cut"),
        }
    }

    /// **Whether this card's attention output projection splits by its contraction in a group of `ranks`**, as the
    /// residency's one answer reads the resident model's shape (`residency::layered_output_splits`): past a pair for the
    /// Bielik plan's one kind, at every size, a pair included, for a Gemma 4 program's layer kinds.
    #[must_use]
    pub fn output_splits(&self, ranks: usize) -> bool {
        let layer_kinds = match &self.program {
            ProgramPart::Gemma4(part) => part
                .metadata
                .gemma4
                .as_ref()
                .and_then(|block| block.kv_layout().ok()),
            ProgramPart::Bielik(_) | ProgramPart::Vox(_) => None,
        };
        layered_output_splits(
            &dense_facts(self.resident_layers(), self.query_heads, layer_kinds),
            ranks,
        )
    }

    /// The layers a resident model has, zero before one is.
    fn resident_layers(&self) -> usize {
        self.program.layers().unwrap_or(0)
    }

    /// Whether this engine runs its batched steps tensor-parallel.
    #[must_use]
    pub fn is_tensor_parallel(&self) -> bool {
        self.tensor
            .as_ref()
            .is_some_and(|state| state.meeting.is_some())
    }

    /// **The step's view of the state**, or `None` on an engine that is not tensor-parallel. Arms
    /// this card's signals and meets the others.
    pub(super) fn tensor_frame(&mut self, width: usize) -> io::Result<Option<TensorStep>> {
        // a card that holds its shards alone answers no ordinary plan (ADR-0049 slice S24-5)
        self.admit_sharded_pass(width)?;
        let Some(state) = self.tensor.as_mut() else {
            return Ok(None);
        };
        let (Some(map), Some(meeting)) = (state.map.clone(), state.meeting.clone()) else {
            return Ok(None);
        };
        if self
            .stage
            .as_ref()
            .is_some_and(|port| !(port.first() && port.last()))
        {
            return Err(refused("a pipeline stage does not run tensor-parallel"));
        }
        // A pass wider than one token tile would run the ordinary plan: only an engine that holds
        // the whole model reaches here with one (a sharded rank was refused above), and every card
        // of such a group runs it alike.
        if width > MAX_TENSOR_WIDTH {
            return Ok(None);
        }
        let layers = state.layers.clone();
        Ok(Some(TensorStep {
            layers,
            frame: state.open_frame(map, meeting, width, 0)?,
        }))
    }
}

impl TensorState {
    /// **One wave of a Gemma 4 rank's step** (ADR-0049 amendment of 2026-12-06): the frame of a pass of `width` rows,
    /// once this card's signals are armed and every card has met. The program asks it before the wave's first dispatch.
    ///
    /// **A chained pass names its lane's page** (`page`, ABI 44 group 41): it arms that page alone and its segments hand
    /// off and gate through it, so the pass before it, on the other page, may still be on any card; an unchained wave
    /// arms page zero.
    ///
    /// # Errors
    ///
    /// A group that is not connected, a page past the bank or a group that chains no pass, a wave past the slots, a
    /// broken meeting, or the injected fault.
    pub(crate) fn frame(&mut self, width: usize, page: Option<usize>) -> io::Result<GroupFrame> {
        let map = match page {
            Some(page) if page >= CHAIN_PAGES => {
                return Err(refused("a chained pass's page past the bank's"));
            }
            Some(page) if page > 0 => self.chain_map.clone(),
            _ => self.map.clone(),
        };
        let (Some(map), Some(meeting)) = (map, self.meeting.clone()) else {
            return Err(refused(
                "a Gemma 4 rank's step in a group that is not connected, or a chained pass of a group that chains none",
            ));
        };
        if (width * self.row_values * 4) as u64 > self.slot_bytes {
            return Err(refused("a Gemma 4 rank's wave past its exchange slots"));
        }
        self.open_frame(map, meeting, width, page.unwrap_or(0))
    }

    /// **Why this card cannot run a chained pass of its group** (ABI 44 group 41); `None` when it can: a connected
    /// group in one process, with no diagnostic that reads the signals between passes.
    pub(crate) fn chain_refusal(&self) -> Option<&'static str> {
        if self.chain_map.is_none() || self.map.is_none() || self.meeting.is_none() {
            return Some(
                "this tensor group chains no greedy step (a connected group in one process only)",
            );
        }
        if crate::diagnostics::on(crate::diagnostics::Instrument::TpCensus) {
            return Some("a tensor diagnostic reads the signals between passes");
        }
        None
    }

    /// Arms this card's signals of bank page `page`, meets the others and answers the step's frame of a pass of
    /// `width` rows.
    fn open_frame(
        &mut self,
        map: Arc<ExchangeMap>,
        meeting: Arc<TensorMeeting>,
        width: usize,
        page: usize,
    ) -> io::Result<GroupFrame> {
        let state = self;
        // past a pair, the two-shot all-gathers' signals too, once a class runs two-shot (S24-9)
        let gathers = state
            .group
            .pair_peer()
            .is_none()
            .then(|| state.exchange_layers * 2);
        let count = state.exchange_layers
            * 2
            * if gathers.is_some() && state.exchange.any_two_shot() {
                2
            } else {
                1
            };
        // (a chained pass's page: its signals one bank on)
        let first = page * bank_signals(state.exchange_layers, gathers.is_some());
        for slot in first..first + count {
            state
                .signals
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        // a member arms every remote rank's proxies of the same signals before it meets (ABI 25; a member chains none,
        // so its page is zero)
        if let Some(remote) = state.remote.as_ref() {
            remote.link.arm(&(0..count).collect::<Vec<usize>>())?;
        }
        // a failure record standing from an earlier step: the group is fenced (`tenta_tensor_parallel::flags`)
        if let Some(refusal) = state
            .flag_block
            .as_ref()
            .and_then(|block| block.refusal(state.group.rank()))
        {
            return Err(io::Error::other(refusal));
        }
        meeting.wait_word(pass_word(width))?;
        crate::kernels::group::count_frame(state.group.rank(), &mut state.frames)?;
        Ok(GroupFrame::of(FrameParts {
            rank: state.group.rank(),
            partial: state.partial_feed.va(),
            tree: state.tree.as_ref().map_or(0, MemoryBuffer::va),
            adds: Arc::clone(&state.adds),
            map,
            row_values: state.row_values,
            slot_bytes: state.slot_bytes,
            meeting,
            algorithm: state.exchange.algorithm(width),
            gathers,
            width,
            remote: state
                .remote
                .as_ref()
                .map(|remote| remote.cuts(state.group.rank())),
            bf16: state.bf16,
            flag_block: state.flag_block.clone(),
        }))
    }
}

impl NativePrefillEngine {
    /// **One product over a shard**, the way `row_stage` plans a projection but over weights at an
    /// address of their own.
    pub(super) fn shard_stage(
        &mut self,
        plane: Plane,
        weights: u64,
        output: u64,
        activation: u64,
        tokens: usize,
        real: usize,
    ) -> io::Result<Dispatch> {
        let group_rows = super::super::qwen::RESIDENT_ROW_GROUP;
        if real == 1
            && matches!(plane.kind, Kind::Q4 | Kind::Q6)
            && plane.rows.is_multiple_of(group_rows)
        {
            let program = if plane.kind == Kind::Q4 {
                Program::Q4GemmF16T1c
            } else {
                Program::Q6GemmF16T1c
            };
            return Ok(Dispatch {
                program,
                workgroups: (plane.rows / group_rows) as u32,
                barrier: true,
                arguments: super::super::qwen::gemm_arguments(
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
            });
        }
        super::super::product::matrix_product(Product {
            plane,
            weights,
            scales: 0,
            output,
            activation,
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
    }

    /// **The attention output of layer `index` on a card that attends its share of the heads**
    /// (ADR-0049 slice S24-7b), its attended rows in `vas.attention`, compact, into `vas.projected`:
    ///
    /// - **a pair gathers**: each card converts its heads' columns into the output projection's
    ///   input tile — its own buffer and the other card's, the slots of this cut's parity — and once
    ///   the other's half has landed projects the whole tile through the whole plane (`output`), so
    ///   its attention and output projection answer one card's bits;
    /// - **past a pair** each card converts its heads' columns alone, projects them through its
    ///   steps of the output projection into a partial, and the rank tree adds every card's.
    ///
    /// Either way the layer's first exchange is cut here, before the feed-forward's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tensor_attention_out(
        &mut self,
        plan: &mut Vec<Dispatch>,
        step: &mut TensorStep,
        index: usize,
        shard: &AttentionShard,
        output: Plane,
        vas: &Vas,
        count: usize,
        real: usize,
    ) -> io::Result<()> {
        let heads = self.heads;
        let frame = &mut step.frame;
        let parity = frame.next_parity();
        match shard.output {
            None => {
                // the pair's gather: this card's heads are one run of a group of sixteen tokens'
                // tile, at the columns its first query head starts at
                let tile_at = (heads.first_query() * DENSE_HEAD_DIM * 16 * 2) as u64;
                let (own, peer) = (frame.map.pair_from(parity), frame.map.pair_on(parity));
                for (target, barrier) in [(own, true), (peer, false)] {
                    let mut converted = self.half_stage(
                        target + tile_at,
                        vas.attention,
                        heads.query_width(),
                        count,
                    )?;
                    // the tile's group of tokens strides over the whole row, every head's columns
                    for (at, value) in &mut converted.arguments {
                        if *at == 24 {
                            *value = (HIDDEN / 256 * 8_192) as u64;
                        }
                    }
                    converted.barrier = barrier;
                    plan.push(converted);
                }
                // a member sends this card's columns of the other's tile (ABI 25): one run a group
                // of sixteen tokens, the tile's group of tokens striding over the whole row
                frame.wrote(
                    peer + tile_at,
                    (
                        heads.query_width() * 16 * 2,
                        HIDDEN * 16 * 2,
                        count.div_ceil(16),
                    ),
                )?;
                frame.cut(&mut self.runner, plan, 2 * index)?;
                // from here both cards hold every head's attended row
                plan.push(self.row_stage(output, vas.projected, own, count, real)?);
                Ok(())
            }
            Some(columns) => {
                plan.push(self.half_stage(
                    vas.half_hidden,
                    vas.attention,
                    heads.query_width(),
                    count,
                )?);
                plan.push(self.shard_stage(
                    columns,
                    columns.offset,
                    frame.partial,
                    vas.half_hidden,
                    count,
                    real,
                )?);
                frame.all_reduce(
                    &mut self.runner,
                    plan,
                    (2 * index, parity),
                    vas.projected,
                    real,
                )
            }
        }
    }

    /// **The feed-forward of layer `index`, all-reduced**: this card's share of the gate and up
    /// rows, the gated activation over them, the down projection over the same share of the width,
    /// the exchange of its partial and the sum of every card's (the pair's two-operand add, or the
    /// rank tree past it).
    pub(super) fn tensor_feed(
        &mut self,
        plan: &mut Vec<Dispatch>,
        step: &mut TensorStep,
        index: usize,
        vas: &Vas,
        count: usize,
        real: usize,
    ) -> io::Result<()> {
        let shard = step.layers[index];
        let frame = &mut step.frame;
        plan.push(self.shard_stage(
            shard.gate,
            shard.gate_va,
            vas.gate,
            vas.half_hidden,
            count,
            real,
        )?);
        let mut up =
            self.shard_stage(shard.up, shard.up_va, vas.up, vas.half_hidden, count, real)?;
        up.barrier = false;
        plan.push(up);
        let width = shard.gate.rows;
        let steps = width / 128;
        let shift = Self::width_slice_shift(steps)?;
        plan.push(Dispatch {
            program: Program::SiluHalf,
            workgroups: ((count / 16) << shift) as u32,
            barrier: true,
            arguments: vec![
                (0, vas.half_feed),
                (8, vas.gate),
                (16, vas.up),
                (24, u64::from((-std::f32::consts::LOG2_E).to_bits())),
                (28, u64::from(1.0f32.to_bits())),
                (32, width as u64),
                (36, u64::from(steps as u32 >> shift)),
                (40, (width / 256 * 8_192) as u64),
                (48, u64::from(shift)),
            ],
        });
        plan.push(self.shard_stage(
            shard.down,
            shard.down_va,
            frame.partial,
            vas.half_feed,
            count,
            real,
        )?);
        // the partial goes to every peer's slot for this card's rank, of this cut's parity
        let parity = frame.next_parity();
        frame.all_reduce(
            &mut self.runner,
            plan,
            (2 * index + 1, parity),
            vas.projected,
            real,
        )
    }

    /// **Publishes the last segment of the step with the completion signal, and waits for it.**
    pub(super) fn tensor_finish(
        &mut self,
        plan: &[Dispatch],
        step: &mut TensorStep,
    ) -> io::Result<()> {
        step.frame.finish(&mut self.runner, plan)
    }
}

#[cfg(test)]
mod bank_tests {
    use super::*;
    use crate::kernels::group::frame::{rank_tree, two_shot_sum};
    use crate::kernels::group::slot_parity;
    use crate::kernels::qwen::ElementwiseOp;
    use tenta_tensor_parallel::partition::rank_tree_sum;

    /// Runs the rank tree's dispatches as a device would, one add after another over one value an
    /// address, and answers what `output` holds.
    fn run_tree(ranks: usize, leaves: &[f32]) -> (f32, Vec<(u64, u64, u64)>) {
        let addresses: Vec<u64> = (0..ranks).map(|rank| 0x1000 * (rank as u64 + 1)).collect();
        let (scratch, stride, output) = (0x10_0000, 0x100, 0x20_0000);
        let adds = rank_tree_adds(ranks).unwrap();
        let plan = rank_tree(&adds, &addresses, scratch, stride, output);
        let mut memory: std::collections::BTreeMap<u64, f32> = addresses
            .iter()
            .copied()
            .zip(leaves.iter().copied())
            .collect();
        for (out, left, right) in &plan {
            let value = memory[left] + memory[right];
            memory.insert(*out, value);
        }
        (memory[&output], plan)
    }

    /// **A dense card's dispatches of the rank tree answer rule 2 bit for bit** for every group of
    /// three to eight cards: run in plan order over
    /// partials that show their order in their bits, the residual is `rank_tree_sum` of the
    /// partials in rank order, every intermediate sum has a slot of its own below the `N − 2`
    /// the card cuts, no add writes a partial, and only the last writes the residual.
    ///
    /// **Mutation caught:** the card's own partial put first (every card would add another
    /// order), an intermediate written over a partial or the residual, or a slot past the buffer.
    #[test]
    fn a_dense_cards_tree_adds_are_the_rank_tree() {
        let mut state = 0x9e37_79b9_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let exponent = (state % 21) as i32 - 10;
            let mantissa = 1.0 + (state >> 20) as f32 / (1_u64 << 44) as f32;
            let sign = if state & 1 == 0 { 1.0 } else { -1.0 };
            sign * mantissa * 2.0_f32.powi(exponent)
        };
        for ranks in 3..=crate::kernels::group::MAX_GROUP_CARDS {
            for _ in 0..500 {
                let leaves: Vec<f32> = (0..ranks).map(|_| next()).collect();
                let (sum, plan) = run_tree(ranks, &leaves);
                assert_eq!(sum.to_bits(), rank_tree_sum(&leaves).to_bits(), "{ranks}");
                assert_eq!(plan.len(), ranks - 1);
                for (at, (out, left, right)) in plan.iter().enumerate() {
                    assert!(*left != *out && *right != *out);
                    if at + 1 == plan.len() {
                        assert_eq!(*out, 0x20_0000);
                    } else {
                        assert!(*out >= 0x10_0000 && *out < 0x10_0000 + 0x100 * (ranks as u64 - 2));
                    }
                    assert!(*out >= 0x10_0000, "no partial is written");
                }
            }
        }
        // three cards: (p0 + p1) into the first slot, then that and p2 into the residual
        let (_, plan) = run_tree(3, &[1.0, 2.0, 3.0]);
        assert_eq!(
            plan,
            [(0x10_0000, 0x1000, 0x2000), (0x20_0000, 0x10_0000, 0x3000)]
        );
    }

    /// **A dense card's two-shot all-reduce answers one-shot's bits** (ADR-0049 S24-9): for every
    /// group of three to eight, the reduce-scatter's copies, each owner's rank tree over its slice
    /// into its slice of the output and its gather, and the gathered copies — run phase by phase
    /// over a model of every card's memory, value by value — leave every card's output holding
    /// `rank_tree_sum` of the cards' partials at every element, which the one-shot adds leave.
    ///
    /// **Mutation caught:** a slice summed out of rank order, sent to another rank's slot or offset,
    /// gathered into the reduce's parity, or an owner's root written outside its slice.
    #[test]
    fn a_dense_two_shot_answers_one_shots_bits() {
        use crate::kernels::group::SlotRoad;
        const WIDTH: usize = 2 * 400;
        let slot = |receiver: usize, sender: usize, parity: usize| {
            0x1000_0000 * (receiver as u64 + 1)
                + 0x10_0000 * sender as u64
                + 0x8_0000 * parity as u64
        };
        let partial = |rank: usize| 0xa000_0000 + 0x100_0000 * rank as u64;
        let scratch = |rank: usize| 0xb000_0000 + 0x1000_0000 * rank as u64;
        let output = |rank: usize| 0xd000_0000 + 0x100_0000 * rank as u64;
        let word = |dispatch: &Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .rev()
                .find(|(at, _)| *at == offset)
                .map_or(0, |(_, value)| *value)
        };
        let run = |plan: &[Dispatch], memory: &mut std::collections::BTreeMap<u64, f32>| {
            for dispatch in plan {
                let read = |memory: &std::collections::BTreeMap<u64, f32>, at: u64| {
                    *memory
                        .get(&at)
                        .unwrap_or_else(|| panic!("{at:#x} unwritten"))
                };
                if dispatch.program == Program::CopyList {
                    let count = word(dispatch, 0) & 0xffff_ffff;
                    for range in 0..count as usize {
                        let at = 8 + 24 * range;
                        for value in 0..word(dispatch, at + 16) * 4 {
                            let moved = read(memory, word(dispatch, at + 8) + 4 * value);
                            memory.insert(word(dispatch, at) + 4 * value, moved);
                        }
                    }
                } else {
                    assert_eq!(word(dispatch, 28), ElementwiseOp::Add as u64);
                    for value in 0..word(dispatch, 24) {
                        let a = read(memory, word(dispatch, 8) + 4 * value);
                        let b = read(memory, word(dispatch, 16) + 4 * value);
                        memory.insert(word(dispatch, 0) + 4 * value, a + b);
                    }
                }
            }
        };
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for ranks in 3..=crate::kernels::group::MAX_GROUP_CARDS {
            let answers: Vec<TensorPeer> = (0..ranks)
                .map(|receiver| TensorPeer {
                    rank: receiver,
                    signals: 0x100_0000 * (receiver as u64 + 1),
                    received: (0..ranks)
                        .map(|sender| {
                            if sender == receiver {
                                [0, 0]
                            } else {
                                [slot(receiver, sender, 0), slot(receiver, sender, 1)]
                            }
                        })
                        .collect(),
                    roads: vec![SlotRoad::Peer; ranks],
                    logits: 0,
                    flags: 0,
                })
                .collect();
            let adds = rank_tree_adds(ranks).unwrap();
            let maps: Vec<ExchangeMap> = (0..ranks)
                .map(|rank| {
                    ExchangeMap::of(TensorRank::new(rank, ranks).unwrap(), &answers, 4).unwrap()
                })
                .collect();
            let twos: Vec<TwoShot> = maps
                .iter()
                .map(|map| TwoShot::of(map.group(), WIDTH).unwrap().unwrap())
                .collect();
            let values: Vec<Vec<f32>> = (0..ranks)
                .map(|_| {
                    (0..WIDTH)
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            let exponent = (state % 21) as i32 - 10;
                            (1.0 + (state >> 40) as f32 / (1u64 << 24) as f32)
                                * 2.0_f32.powi(exponent)
                                * if state & 2 == 0 { 1.0 } else { -1.0 }
                        })
                        .collect()
                })
                .collect();
            let mut memory = std::collections::BTreeMap::new();
            for (rank, card) in values.iter().enumerate() {
                for (at, value) in card.iter().enumerate() {
                    memory.insert(partial(rank) + 4 * at as u64, *value);
                }
            }
            for (rank, (map, two)) in maps.iter().zip(&twos).enumerate() {
                run(&two.scatter(map, 1, partial(rank)), &mut memory);
            }
            for (rank, (map, two)) in maps.iter().zip(&twos).enumerate() {
                let (plan, _) = two_shot_sum(
                    map,
                    (&adds, scratch(rank), EXCHANGE_BYTES as u64),
                    partial(rank),
                    (1, 0),
                    output(rank),
                    (two, false),
                );
                run(&plan, &mut memory);
            }
            for (rank, (map, two)) in maps.iter().zip(&twos).enumerate() {
                run(&two.gathered(map, 0, output(rank)), &mut memory);
            }
            for rank in 0..ranks {
                for at in 0..WIDTH {
                    let partials: Vec<f32> = values.iter().map(|card| card[at]).collect();
                    assert_eq!(
                        memory[&(output(rank) + 4 * at as u64)].to_bits(),
                        rank_tree_sum(&partials).to_bits(),
                        "{ranks} cards, rank {rank}, element {at}"
                    );
                }
            }
        }
    }

    /// The exchanges a dense pass cuts, in order (`layers` layers): a layer's attention output
    /// (`2i`, the pair's gather or a larger group's all-reduce) where the attention splits by key
    /// heads (ADR-0049 S24-7b), then its feed-forward's (`2i + 1`). **A model of the sequence, not a
    /// trace**: a pass is built only against a card's runner, so this writes out the order the layer
    /// loops cut in (`tensor_attention_out`, then `tensor_feed`, each `GroupFrame::cut` once); the
    /// emulated and paired runs on the card are what hold the built passes to it.
    fn dense_cuts(layers: usize, attention_splits: bool) -> Vec<usize> {
        let mut cuts = Vec::new();
        for layer in 0..layers {
            if attention_splits {
                cuts.push(2 * layer);
            }
            cuts.push(2 * layer + 1);
        }
        cuts
    }

    /// Whether a slot rule lets a sender overwrite a slot its receiver has not read: cut `k + 1`'s
    /// partial is written behind cut `k`'s gate — the same gate behind which the receiver reads cut
    /// `k`'s slot — so the two must use different slots; cut `k + 2` is ordered after the read.
    fn races(parity: impl Fn(usize, usize) -> usize, cuts: &[usize]) -> Option<usize> {
        (1..cuts.len()).find(|&k| parity(k - 1, cuts[k - 1]) == parity(k, cuts[k]))
    }

    /// **No dense receive slot is written before the gate that orders its last read** (ADR-0049
    /// S24-7b, the S24-6 review's rule for the dense engine): with the attention split by key heads
    /// every layer cuts two exchanges, and the slot parity of the pass's `k`-th cut is
    /// `slot_parity(k)`, alternating, for every dense group of two to eight cards as the residency
    /// rule decides its attention (split for all of them over Bielik's eight key heads) and for a
    /// group whose attention stays whole (a narrow cache). Where the attention stays whole the cut
    /// count's parity is the layer's, so the dense engine's slots there are the ones they were.
    ///
    /// **Mutation caught:** the parity taken from the layer again (the rule before S24-7b): a split
    /// layer's attention and feed-forward cuts share a slot, and a sender's feed-forward partial
    /// lands on the attended rows its receiver has not yet read.
    #[test]
    fn no_dense_slot_is_reused_before_its_read_is_ordered() {
        let facts = dense_facts(40, 32, None);
        // past Bielik's eight key heads (ABI 24's groups of nine to thirty-two) the dense engine
        // keeps its attention whole by name, and the whole attention's cuts are checked below
        for ranks in 9..=crate::kernels::group::MAX_GROUP_CARDS {
            assert!(
                !tenta_tensor_parallel::residency::attention_splits(
                    &facts,
                    ranks,
                    AttentionInputs::default(),
                ),
                "{ranks}"
            );
        }
        for ranks in 2..=8 {
            let attention = tenta_tensor_parallel::residency::attention_splits(
                &facts,
                ranks,
                AttentionInputs::default(),
            );
            assert!(
                attention,
                "Bielik's eight key heads split over {ranks} cards"
            );
            let cuts = dense_cuts(40, attention);
            assert_eq!(cuts.len(), 80, "two exchanges a layer");
            assert_eq!(races(|k, _| slot_parity(k), &cuts), None, "{ranks}");
            // the layer's own parity, the rule before S24-7b, races at the first layer
            assert_eq!(
                races(|_, exchange| (exchange / 2) & 1, &cuts),
                Some(1),
                "{ranks}"
            );
        }
        // a whole attention cuts the feed-forward's alone, and the cut count's parity is the
        // layer's: the dense engine's slots before S24-7b, bit for bit
        let narrow = AttentionInputs {
            narrow_cache: true,
            ..AttentionInputs::default()
        };
        assert!(!tenta_tensor_parallel::residency::attention_splits(
            &facts, 2, narrow
        ));
        let whole = dense_cuts(40, false);
        assert_eq!(races(|k, _| slot_parity(k), &whole), None);
        assert!(
            whole
                .iter()
                .enumerate()
                .all(|(k, exchange)| slot_parity(k) == (exchange / 2) & 1)
        );
        // **Two-shot past a pair** (S24-9): every all-reduce cuts its reduce-scatter as `e` and
        // its all-gather right after as `2 · layers + e`, every one a signal of the bank's own,
        // and the cut count's parity still alternates; the exchange-numbered rule would put a
        // reduce and its gather on one parity
        for attention in [true, false] {
            let two_shot: Vec<usize> = dense_cuts(40, attention)
                .into_iter()
                .flat_map(|exchange| [exchange, 2 * 40 + exchange])
                .collect();
            assert_eq!(races(|k, _| slot_parity(k), &two_shot), None);
            assert!(
                two_shot
                    .iter()
                    .all(|exchange| *exchange < bank_signals(40, true))
            );
            assert!(races(|_, exchange| exchange & 1, &two_shot).is_some());
        }
    }

    /// **A dense card's attention split is the one the host charged** (ADR-0049 S24-7b): over a
    /// half-precision cache the cut splits Bielik's eight key heads for every group of two to eight
    /// cards, each card its floor share — the share whose programs exist — and the cut's decision
    /// and cache row are held to the residency rule, refused by name where either differs; a narrow
    /// cache keeps the attention whole on both sides; nine cards are the grid's. The share programs
    /// exist for one to four key heads and the whole model, and for no other count.
    ///
    /// **Mutation caught:** a cut that keeps the attention whole where the host charged a split (or
    /// the reverse), a cache row of another rank's share admitted, or a share count with no program
    /// handed one.
    #[test]
    fn a_dense_cards_attention_split_is_the_charged_one() {
        let facts = dense_facts(40, 32, None);
        // past the eight key heads the dense engine's attention is whole (no dense grid)
        for ranks in 9..=crate::kernels::group::MAX_GROUP_CARDS {
            assert!(!dense_cache_split(&facts, ranks, false), "{ranks}");
        }
        for ranks in 2..=8 {
            let split = dense_cache_split(&facts, ranks, false);
            assert!(split, "{ranks}");
            let shares = key_head_shares(32, 8, ranks).unwrap();
            for (rank, share) in shares.iter().enumerate() {
                let group = TensorRank::new(rank, ranks).unwrap();
                let heads = dense_heads(&facts, Some(group), split).unwrap();
                assert_eq!(heads, DenseHeads::of_share(share));
                assert_eq!(heads.query_width(), 4 * heads.kv_elements());
                assert!(heads.programs().is_some(), "{ranks} {rank}");
                assert!(
                    admit_dense_attention_residency(&facts, group, false, split, heads).is_ok()
                );
                // a cut that kept the attention whole where the host charged the split
                let refusal =
                    admit_dense_attention_residency(&facts, group, false, false, DenseHeads::WHOLE)
                        .unwrap_err()
                        .to_string();
                assert!(refusal.contains("residency rule"), "{refusal}");
                // a cache row of another count than the rule names for this rank
                let other = DenseHeads {
                    key_heads: heads.key_heads % 4 + 1,
                    ..heads
                };
                assert!(
                    admit_dense_attention_residency(&facts, group, false, split, other).is_err()
                );
            }
        }
        // a narrow cache keeps it whole, and a cut that split it anyway is refused
        assert!(!dense_cache_split(&facts, 2, true));
        let group = TensorRank::new(0, 2).unwrap();
        assert!(
            admit_dense_attention_residency(&facts, group, true, false, DenseHeads::WHOLE).is_ok()
        );
        let share = dense_heads(&facts, Some(group), true).unwrap();
        assert!(admit_dense_attention_residency(&facts, group, true, true, share).is_err());
        // past the key heads, the grid's
        assert!(!dense_cache_split(&facts, 9, false));
        for key_heads in 0..=9 {
            let heads = DenseHeads {
                first_key: 0,
                key_heads,
            };
            assert_eq!(
                heads.programs().is_some(),
                matches!(key_heads, 1..=4 | 8),
                "{key_heads}"
            );
        }
    }

    /// **A dense card's bank is cut and released over one count**: two exchanges a layer, every
    /// layer's (S24-E review M2).
    #[test]
    fn a_dense_bank_holds_two_signals_a_layer() {
        assert_eq!(bank_signals(32, false), 64);
        assert_eq!(bank_signals(1, false), 2);
        // past a pair, every exchange's two-shot gather twin (S24-9)
        assert_eq!(bank_signals(32, true), 128);
    }

    /// **Bielik 7B v3's planes at full scale, laid out one after another** (row-major `Q4_K`, 144
    /// bytes a 256-column step, where the file's `ffn_down` is `Q6_K`): 40 layers of an
    /// 11,264-wide feed-forward, each its attention planes then its feed-forward, then a tail of the
    /// head and the embedding; with the layers' starts and the arena's length.
    fn bielik() -> (Vec<LayerPlan>, Vec<u64>, u64) {
        let at = std::cell::Cell::new(0_u64);
        let next = |rows: usize, columns: usize| {
            let plane = Plane::row_major(at.get(), rows, columns, Kind::Q4, 144);
            at.set(at.get() + plane.bytes as u64);
            plane
        };
        let mut layers = Vec::new();
        let mut starts = Vec::new();
        for _ in 0..40 {
            starts.push(at.get());
            layers.push(LayerPlan {
                query: next(4_096, 4_096),
                key: next(1_024, 4_096),
                value: next(1_024, 4_096),
                output: next(4_096, 4_096),
                gate: next(11_264, 4_096),
                up: next(11_264, 4_096),
                down: next(4_096, 11_264),
                attention_norm: Vec::new(),
                feed_forward_norm: Vec::new(),
            });
        }
        starts.push(at.get());
        let arena = at.get() + 2 * 32_128 * 16 * 144;
        (layers, starts, arena)
    }

    /// **A rank of a dense group holds its feed-forward shards of the stage's window, packed**
    /// (ADR-0049 slice S24-5) for groups of two, three and eight cards (22/22, 14/15/15 and
    /// 5/6/5/6/5/6/5/6 of the 44 units, as the card's `weights_held` showed): the window the cut narrows
    /// a rank's arena to is the residency rule's bytes, its gate and up rows a run of it each and
    /// the whole planes off it, its steps of each down projection's 4,096 rows one packed run — the
    /// plane a product over its steps reads — and, with the attention whole, the attention and the
    /// tail whole. **With the attention split by key heads** (slice S24-7b: `4, 4`, `2, 3, 3` and
    /// one each of the eight key heads) its query heads' rows of the query projection and its key
    /// heads' rows of the key and value projections are a run each and the rest off it, a pair
    /// holds the output projection whole, and past a pair its heads' steps of every one of the
    /// output projection's rows are one packed run.
    ///
    /// **Mutation caught:** the dense window left whole (the S24-4 rule), a rank's runs not packed
    /// together, a replicated plane cut, another rank's heads held, or a pair's output projection
    /// cut.
    #[test]
    fn a_dense_rank_holds_its_shards_packed() {
        let (layers, starts, arena) = bielik();
        let facts = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Dense,
            layers: 40,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            recurrence: None,
        };
        let stage = crate::kernels::tiers::StageWindow::of(&starts, 0..40, arena).unwrap();
        let model = shard_model(&layers, arena, facts);
        let packed = |window: &crate::kernels::tiers::StageWindow, runs: &[(u64, u64)]| {
            let mut at = window.local(runs[0].0, runs[0].1 - runs[0].0).unwrap();
            for (from, to) in runs {
                assert_eq!(window.local(*from, to - from), Some(at));
                at += to - from;
            }
        };
        let row_run = |plane: &Plane, rows: &std::ops::Range<usize>| {
            let (start, length) = row_run_row_major(
                plane.rows,
                plane.columns,
                plane.block_bytes,
                rows.start,
                rows.len(),
            )
            .unwrap();
            (plane.offset + start as u64, length as u64)
        };
        for (ranks, units, keys) in [
            (2, vec![22, 22], vec![4, 4]),
            (3, vec![14, 15, 15], vec![2, 3, 3]),
            (8, vec![5, 6, 5, 6, 5, 6, 5, 6], vec![1; 8]),
        ] {
            for attention in [false, true] {
                let mut first_row = 0;
                let mut first_key = 0;
                for (rank, held) in units.iter().enumerate() {
                    let group = TensorRank::new(rank, ranks).unwrap();
                    let window = shard_window(&stage, &layers, facts, group, attention).unwrap();
                    assert!(admit_packed_shards(&window, &layers, facts, group, attention).is_ok());
                    // a shape of layer kinds is never read by the model-wide shares: a split attention is refused
                    let kinds = ShapeFacts {
                        layer_kinds: tenta_core_types::KvLayout::new(
                            &[false; 40],
                            40,
                            tenta_core_types::AttentionWidths {
                                kv_elements: 1024,
                                head_dim: 128,
                                rotated_pairs: 64,
                                window: Some(1024),
                            },
                            tenta_core_types::AttentionWidths {
                                kv_elements: 1024,
                                head_dim: 128,
                                rotated_pairs: 64,
                                window: None,
                            },
                        ),
                        ..facts
                    };
                    let refused = admit_packed_shards(&window, &layers, kinds, group, attention);
                    if attention {
                        assert_eq!(
                            refused.expect_err("refused").to_string(),
                            LAYER_KINDS_PACKED_REFUSED
                        );
                    }
                    // the whole stage holds every rank's runs with the others' between them
                    assert!(admit_packed_shards(&stage, &layers, facts, group, attention).is_err());
                    assert_eq!(
                        window.bytes(),
                        model.rank_weight_bytes(rank, ranks, attention).unwrap(),
                        "rank {rank} of {ranks}"
                    );
                    let rows = first_row..first_row + held * 256;
                    first_row = rows.end;
                    let key_heads = first_key..first_key + keys[rank];
                    first_key = key_heads.end;
                    for layer in &layers {
                        for plane in [&layer.gate, &layer.up] {
                            let (start, length) = row_run(plane, &rows);
                            assert!(window.local(start, length).is_some());
                            assert!(window.local(plane.offset, plane.bytes as u64).is_none());
                        }
                        let runs = shard_tensor(&layer.down)
                            .step_runs(&(rows.start / 256..rows.end / 256))
                            .unwrap();
                        assert_eq!(runs.len(), 4_096);
                        packed(&window, &runs);
                        if !attention {
                            for plane in [&layer.query, &layer.key, &layer.value, &layer.output] {
                                assert!(window.local(plane.offset, plane.bytes as u64).is_some());
                            }
                            continue;
                        }
                        let queries = key_heads.start * 512..key_heads.end * 512;
                        let kv = key_heads.start * 128..key_heads.end * 128;
                        for (plane, rows) in [
                            (&layer.query, &queries),
                            (&layer.key, &kv),
                            (&layer.value, &kv),
                        ] {
                            let (start, length) = row_run(plane, rows);
                            assert!(window.local(start, length).is_some(), "rank {rank}");
                            assert!(window.local(plane.offset, plane.bytes as u64).is_none());
                        }
                        let output = shard_tensor(&layer.output);
                        if ranks == 2 {
                            assert!(
                                window
                                    .local(layer.output.offset, layer.output.bytes as u64)
                                    .is_some(),
                                "a pair projects the gathered rows whole"
                            );
                        } else {
                            packed(
                                &window,
                                &output
                                    .step_runs(&(queries.start / 256..queries.end / 256))
                                    .unwrap(),
                            );
                            assert!(
                                window
                                    .local(layer.output.offset, layer.output.bytes as u64)
                                    .is_none()
                            );
                        }
                    }
                    assert!(
                        window.local(starts[40], arena - starts[40]).is_some(),
                        "the tail"
                    );
                }
                assert_eq!(first_row, 11_264, "the shares cover the width");
                assert_eq!(first_key, 8, "the shares cover the key heads");
            }
        }
    }
}
