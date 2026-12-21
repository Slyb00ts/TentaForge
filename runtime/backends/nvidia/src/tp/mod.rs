// =============================================================================
// File: mod.rs
// Description: Tensor-parallel decode of the hybrid Qwen 3.8 (qwen35, MXFP4 W4A4) across 2, 4 or 8 sm_86 cards of
//              one process: every rank is the single-card `Engine` over its shards, one host thread a rank, and
//              the two products a layer whose contraction the group splits are completed by a device-flag
//              all-reduce in the rank tree before their residual add.
// Example: let mut group = TensorGroup::<Engine>::load(&cards, path, limits, None)?; group.step(&rows, 1)?; group.logits(0)?
// =============================================================================

//! **What a rank holds** (rank `r` of `N`, the plan in [`shard::plans`], the cuts of `tenta_tensor_parallel`'s
//! partition core):
//!
//! - *Feed-forward*: rows `feed_forward_shares` of `ffn_gate` and `ffn_up` (Qwen 3.8 27B, four ranks: 4352 of
//!   17408 each), and the same columns of `ffn_down`'s contraction.
//! - *Recurrent layers* (three of every four): value heads `recurrence_shares` (12 of 48): their value rows of
//!   `attn_qkv`, their rows of `attn_gate`, of `ssm_alpha`/`ssm_beta` (padded with zero rows to a whole 16-row
//!   tile; the delta rule reads them at that stride), of `ssm_a`/`ssm_dt.bias`, their columns of `ssm_out`, and
//!   their recurrent state and window. Key head of value head `v` is `v mod key_heads`, so a rank's twelve value
//!   heads read twelve key heads that are not a contiguous run (rank 1: 12..16 then 0..8); the rank carries the
//!   query and key rows of `attn_qkv` and the convolution channels of exactly those key heads, local key head `j`
//!   being that of its `j`-th value head, which the unchanged delta rule's `head mod key_heads` then finds.
//! - *Full-attention layers* (every fourth): key/value heads `key_head_shares` (one of four, so the cards must
//!   divide them), the rows of `attn_q` of the query heads that read them (6 of 24, each its query and gate rows),
//!   of `attn_k`/`attn_v`, their columns of `attn_output`, and their part of the KV pool.
//! - *Vocabulary head*: rows `row_tile_shares` of `output.weight` (62080 of 248320), so each rank computes its
//!   rows of the logits, which [`TensorGroup::<Engine>::logits`] puts together; a row of logits depends on its own weights
//!   alone.
//! - *Replicated*: the embedding, every norm, `ssm_norm` and the output norm; every rank computes the whole
//!   residual stream.
//!
//! **Where the group meets.** The single-card step adds two products a layer into `x`: the mixer's output
//! projection (`ssm_out` or `attn_output`, into `proj`) and `ffn_down` (into `tmp`). On a rank those two run over
//! its slice of the contraction and leave its partial sum; the engine's exchange hook
//! ([`crate::engine::Exchange`]) all-reduces the buffer in place, then the step adds it into `x` exactly as on one
//! card. Every other product contracts over the hidden width, which every rank holds whole, so its rows are bit
//! for bit one card's. A pass of enough rows (a pair or four from 64 rows) runs both reductions
//! by rows instead: a reduce-scatter leaves each rank its own whole rows summed by the same rank tree, the owner adds
//! them into its rows of `x` and takes the norm and the MXFP4 quantiser there (row-local kernels, so one card's bits),
//! and the group gathers the codes the next products read; after the last layer it gathers the rows of `x`.
//!
//! **Why the bits are one card's** (on the exact `f32` exchange; the default 16-bit exchange rounds each partial and
//! each result to BF16, so a group then answers its own bits, one on every rank). The sm_86 product cuts a contraction into eight canonical pieces of `K / 8`,
//! one warp each, and joins them by the balanced tree (ADR-0049 canonical depth 3). A rank of `N` (2, 4 or 8)
//! holds `8 / N` whole pieces (its `K / N` slice must be exactly the rank-th one, which the plan checks: 1536 of
//! 6144 for `ssm_out` and `attn_output`, 4352 of 17408 for `ffn_down`), runs the product cut into those pieces and
//! joined by their own subtree, and the exchange adds the `N` subtrees by the rank tree of `N`. For a power of two
//! that is the eight-leaf tree, so the sum is one card's bits; quantising a slice of the activations is the same
//! per-32-block quantisation as the whole. The piece kernels need each piece a multiple of 128 elements.
//!
//! **The exchange** ([`exchange`]) has no host in the loop, one kernel an all-reduce. By default (groups of 2, 4
//! and 8) it is pairwise: at distance 1, 2, 4 each rank writes into one peer's parity-double-buffered inbox and
//! raises that peer's step word, waits on its own and adds what it received in the rank tree's order (one-shot:
//! the whole partial each step; two-shot past a pair from 163840 elements: halving segments, then gathering them
//! back), so a card reads nothing across the links and writes to one peer at a time. Groups of other sizes
//! run the pull kernel instead: each rank copies its partial into its own inbox, writes
//! its ready word into every rank's flag block, waits until every rank is ready and reads every inbox across the
//! peer mappings (two-shot from 16384 elements). Either way a rank then writes its consumed word into every rank's
//! flag block, which a rank waits for two epochs later before it writes that inbox half again, and every wait is
//! on a card's own memory. The ranks' threads only queue; each card's queue order and the
//! flags order the group. Each rank records its decode step as a CUDA graph on its own card and thread (nothing
//! runs while a stream records, so the ranks' recordings wait on nothing) and replays it; the ranks' graphs then
//! meet at the flags exactly as their launches did.
//!
//! **A rank that stops ends the group, never hangs it.** Every flag wait of the exchange is bounded on the card
//! (`exchange::EXCHANGE_WAIT_BUDGET_NS`, 5 s; `TENTA_NVIDIA_TP_WAIT_MS` for tests): a rank that failed, returned or
//! never launched its part of a step leaves the others waiting that long at most, after which the first to run out
//! records the word it waited on in its own flag block and tells every other rank, whose kernels then end at their
//! next wait. After a step each rank reads its record ([`crate::engine::Engine::settle`]); a call that fails on any
//! rank lets every card finish its queued work (bounded by the same budget) and **fences the group**: the call and
//! every later one refuse with `tensor group fenced: rank r timed out waiting for rank q at its ready word ...`, and
//! dropping the group waits for its cards first, so nothing a peer still reads is freed under it. The cards stay
//! usable: a new group (or engine) on them runs. The one exception is a refusal every rank made alike while the
//! exchange stayed whole (every epoch equal, no record): nothing ran apart, so the group is not fenced. Fault
//! injection: `--diagnostics nvidia-tp-fault=<rank>:<epoch>` makes that rank run no exchange from that all-reduce
//! epoch on.

mod dense_group;
mod dense_shard;
mod exchange;
pub(crate) mod gemma4_group;
pub(crate) mod layered_group;
pub(crate) mod muse_glimmer_group;
mod pool;
mod shard;
mod stream_group;
#[cfg(test)]
mod sync_probe_tests;
pub(crate) use dense_group::{DenseWeights, dense_exchange_bytes, dense_facts};
pub(crate) use dense_shard::DenseCut;
pub(crate) use shard::ROW_TILE;
pub(crate) use stream_group::stream_exchange_bytes;

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tenta_device::plugin::repr::SamplingParamsRepr;
use tenta_execution_artifact::DFlashShape;

use crate::dense::DenseEngine;
use crate::driver::{Arg, Card, Event, PinnedBuffer};
use crate::engine::{
    Engine, EngineError, EngineLimits, EngineShape, GgufSource, Mxfp4Weight, SpeculativeRun,
    StepRow, WeightSource,
};
use crate::loader::GgufFile;

type R<T> = Result<T, EngineError>;

fn fail<E: std::fmt::Debug>(e: E) -> EngineError {
    EngineError(format!("{e:?}"))
}

/// **Why an in-process tensor group of a model of `shape` attaches no DFlash drafter yet**, `None` where its engine
/// attaches one: the routed stream engine's group (a shape that names a routed stream, the group placement's own
/// discriminant) runs no verification, an open gap, and answers every drafter word by this same text, so the host plans
/// no drafter for it and prices none on any rank.
#[must_use]
pub fn tensor_group_drafter_gap(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Option<String> {
    (shape.stream.stream_present != 0).then(|| stream_group::drafter_refused().0)
}

/// **What a tensor group asks of its rank engine** (the hybrid [`Engine`], the [`DenseEngine`]): the name of the card it
/// runs on, the wait for its queued work and its exchange's record, and what the group keeps of the passes it chooses for it.
pub trait GroupRank: Send + 'static {
    /// What the group keeps of the passes it chooses for its ranks: the hybrid group's drafter pass, nothing for others.
    type Passes: Default + Send;

    /// The name of the card the rank runs on ([`card_name`]), what a fence of its group names.
    fn rank_name(&self) -> String;

    /// Waits for every operation queued on the rank's card (bounded: an exchange's waits end by their budget).
    ///
    /// # Errors
    /// A driver refusal.
    fn drain(&self) -> R<()>;

    /// The rank's exchange epoch and stop record; `None` outside a group.
    fn exchange_record(&self) -> Option<R<StopRecord>>;
}

impl GroupRank for Engine {
    type Passes = DrafterPass;

    fn rank_name(&self) -> String {
        card_name(self.card())
    }

    fn drain(&self) -> R<()> {
        Engine::drain(self)
    }

    fn exchange_record(&self) -> Option<R<StopRecord>> {
        Engine::exchange_record(self)
    }
}

impl GroupRank for DenseEngine {
    type Passes = ();

    fn rank_name(&self) -> String {
        card_name(self.card())
    }

    fn drain(&self) -> R<()> {
        Ok(self.card().synchronize()?)
    }

    fn exchange_record(&self) -> Option<R<StopRecord>> {
        DenseEngine::exchange_record(self)
    }
}

/// **A tensor group**: one rank engine a card over its shards, stepped together; the hybrid model's ranks are [`Engine`]s
/// ([`TensorGroup<Engine>`]), a dense model's [`DenseEngine`]s ([`dense_group`]).
pub struct TensorGroup<E: GroupRank> {
    shape: EngineShape,
    ranks: Vec<E>,
    /// The weight bytes each rank read of its source, every tensor once (see [`Self::loaded_weight_bytes`]).
    loaded: Vec<u64>,
    /// What the group's exchange carries between cards.
    wire: exchange::ExchangeWire,
    /// Why the group is fenced, once a call failed part-way on a rank or a snapshot copy failed: every later call
    /// refuses with it.
    fence: Fence,
    /// The ranks' workers, started with the group's first call to every rank ([`Self::together`]).
    pool: Option<pool::RankPool<E>>,
    passes: E::Passes,
}

/// **The hybrid group's choice of the drafter's pass** ([`TensorGroup::choose_pass`]).
#[derive(Default)]
pub struct DrafterPass {
    /// Whether a drafter is attached (every rank holds its share).
    drafting: bool,
    /// The requests the host has admitted (the seats it holds a promise for), told by the serving word.
    admitted: usize,
    last_pass: bool,
    /// A pass forced for every step, for the pass invariance check: `None` leaves the choice to
    /// [`TensorGroup::choose_pass`].
    forced_pass: Option<bool>,
    /// The step ([`Self::ticks`]) each seat was last in, or zero.
    seen: Vec<u64>,
    ticks: u64,
}

/// A seat is live while it was in one of the last this many steps.
const DRAFTING_WINDOW: u64 = 32;

/// The whole rows a group lends rank zero's card at once for sampled picks (eight rows of a 248,320-token vocabulary are
/// 8 MiB of its room).
const SAMPLED_LENT_ROWS: usize = 8;

/// A mixed pass's run ([`crate::engine::MixedRun`]) holding its own tokens, for the ranks' workers.
struct OwnedRun {
    slot: u32,
    first: u32,
    tokens: Vec<u32>,
    decode: bool,
}

/// **A card as a refusal names it**: its PCI address, as `lspci -D` prints it.
#[must_use]
pub(crate) fn card_name(card: &Card) -> String {
    let info = card.info();
    format!(
        "{:04x}:{:02x}:{:02x}.0",
        info.pci_domain, info.pci_bus, info.pci_device
    )
}

/// **Why a group is fenced**, shared with the group's snapshot copies in flight: a copy that fails after its
/// publication returned fences the group it was taken of. A rank is named by its index, so the fence also names the
/// card each rank runs on (a group's ranks need not be on the host's cards in the host's order).
#[derive(Clone, Default)]
struct Fence(Arc<FenceState>);

#[derive(Default)]
struct FenceState {
    why: Mutex<Option<String>>,
    /// `rank 0 on 0000:46:00.0, rank 1 on ...`.
    cards: String,
}

impl Fence {
    /// A fence of a group whose ranks run on the cards `names` names, in rank order.
    fn of_names(names: &[String]) -> Self {
        let cards = names
            .iter()
            .enumerate()
            .map(|(rank, name)| format!("rank {rank} on {name}"))
            .collect::<Vec<_>>()
            .join(", ");
        Self(Arc::new(FenceState {
            why: Mutex::default(),
            cards,
        }))
    }

    fn get(&self) -> Option<String> {
        self.0
            .why
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Fences the group with `why`, unless it already is; answers the refusal every later call makes.
    fn set(&self, why: &str) -> String {
        self.0
            .why
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_with(|| format!("tensor group fenced: {why} ({})", self.0.cards))
            .clone()
    }
}

/// **A tensor group's snapshot page being copied**, out of the cards or back into them: one event a rank, in rank
/// order, each recorded on that rank's stream after its copies of its part of the page
/// ([`TensorGroup::<Engine>::snapshot_slot_async`], [`TensorGroup::<Engine>::restore_slot_async`]).
pub struct GroupSnapshotCopy {
    events: Vec<Event>,
    fence: Fence,
    /// How long one rank's copy may take before the group is fenced: the exchange's wait budget (a copy is queued
    /// behind nothing that waits longer).
    budget: Duration,
    /// The copy's name in a fence: `snapshot copy` or `snapshot restore`.
    what: &'static str,
}

impl GroupSnapshotCopy {
    /// Waits until every rank's part of the page is written, each rank at most the budget.
    ///
    /// # Errors
    /// **A rank whose copy failed or did not complete within the budget fences the group**, named: the page is then
    /// never whole. Every other rank's copy is still waited for, so a refusal leaves no rank that completed still
    /// writing; a rank that ran out of its budget may still write, and the caller keeps the page's memory
    /// allocated.
    pub fn wait(&self) -> R<()> {
        let mut failed: Option<String> = None;
        for (rank, event) in self.events.iter().enumerate() {
            let why = match event.wait_within(self.budget) {
                Ok(true) => continue,
                Ok(false) => format!(
                    "rank {rank}'s {} did not complete within {} ms",
                    self.what,
                    self.budget.as_millis()
                ),
                Err(error) => format!("rank {rank}'s {} failed: {error}", self.what),
            };
            failed.get_or_insert(why);
        }
        match failed {
            None => Ok(()),
            Some(why) => Err(EngineError(self.fence.set(&why))),
        }
    }

    /// Whether every rank's copy has completed, without waiting and without fencing (a failed copy is not complete:
    /// [`Self::wait`] names it).
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.events
            .iter()
            .all(|event| event.wait_within(Duration::ZERO).is_ok_and(|done| done))
    }
}

pub use exchange::ExchangeWire;
pub use exchange::StopRecord;
pub(crate) use exchange::{
    FUSED_ROWS, OVERLAP_FROM_ROWS, OVERLAP_SPANS, PUSH_TWO_SHOT_FROM, STOP_RECORD_BYTES,
    admit_ranks, owned_rows,
};

/// **`apply` on every item, or on none**: where an item's `apply` fails, `undo` is called on each item before it (with
/// its index), in reverse order, and the failure is answered; the failed item is left as its own `apply` left it.
fn all_or_none<T, E>(
    items: &mut [T],
    mut apply: impl FnMut(&mut T) -> Result<(), E>,
    mut undo: impl FnMut(&mut T, usize),
) -> Result<(), E> {
    for index in 0..items.len() {
        if let Err(error) = apply(&mut items[index]) {
            for done in (0..index).rev() {
                undo(&mut items[done], done);
            }
            return Err(error);
        }
    }
    Ok(())
}

impl<E: GroupRank> Drop for TensorGroup<E> {
    /// Waits for every card's queued work first (bounded by the exchange's wait budget), so no rank's buffers are
    /// freed while a peer's kernel may still read them.
    fn drop(&mut self) {
        for rank in &self.ranks {
            let _ = rank.drain();
        }
    }
}

/// The f32 elements one all-reduce of a group carries at most: a step's rows of the hidden width.
const fn exchange_capacity(shape: &EngineShape, limits: &EngineLimits) -> usize {
    limits.max_rows * shape.hidden as usize
}

/// What one rank's load needs besides its source and exchange.
struct RankLoad<'a> {
    card: &'a Arc<Card>,
    shape: EngineShape,
    plan: &'a shard::RankPlan,
    limits: EngineLimits,
    layers_limit: Option<usize>,
    /// Whether the rank's pools hold E4M3 codes ([`Engine::from_source_with`]).
    kv_e4m3: bool,
}

impl RankLoad<'_> {
    /// The rank's engine over its shards of `whole`, and the bytes of the shards it read.
    fn build(
        self,
        whole: &mut dyn WeightSource,
        exchange: exchange::FlagExchange,
    ) -> R<(Engine, u64)> {
        let mut source = Counted {
            inner: shard::ShardSource {
                inner: whole,
                shape: self.shape,
                plan: self.plan,
            },
            read: std::collections::BTreeMap::new(),
        };
        let engine = Engine::from_source_with(
            self.card,
            &self.plan.shape(&self.shape),
            &mut source,
            self.limits,
            self.layers_limit,
            Some(Box::new(exchange)),
            self.kv_e4m3,
        )?;
        Ok((engine, source.read.values().sum()))
    }
}

/// A source that remembers the bytes of every tensor it answered, by name, so a tensor read twice counts once.
struct Counted<S> {
    inner: S,
    read: std::collections::BTreeMap<String, u64>,
}

impl<S: WeightSource> WeightSource for Counted<S> {
    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        self.inner.dims(name)
    }

    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
        let weight = self.inner.mxfp4(name)?;
        self.read.insert(
            name.to_owned(),
            (weight.data.len() + weight.scale.len()) as u64,
        );
        Ok(weight)
    }

    fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
        let bytes = self.inner.bf16(name)?;
        self.read.insert(name.to_owned(), bytes.len() as u64);
        Ok(bytes)
    }

    fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
        let bytes = self.inner.f32s(name)?;
        self.read.insert(name.to_owned(), bytes.len() as u64);
        Ok(bytes)
    }

    /// A launch word read on the host, never a resident weight: not counted.
    fn scalar(&mut self, name: &str) -> R<Option<f32>> {
        self.inner.scalar(name)
    }
}

impl TensorGroup<Engine> {
    /// Loads the GGUF at `path` onto `cards` (rank `r` on `cards[r]`; 2, 4 or 8 sm_86 cards), each rank reading the
    /// file on its own thread and keeping its shards; `limits` and `layers_limit` as [`Engine::from_gguf`].
    ///
    /// # Errors
    /// A group the model does not divide into whole canonical pieces, a refused peer access, or what
    /// [`Engine::from_source`] refuses on any rank.
    pub fn load(
        cards: &[Arc<Card>],
        path: &Path,
        limits: EngineLimits,
        layers_limit: Option<usize>,
    ) -> R<Self> {
        Self::load_carrying(cards, path, limits, layers_limit, None)
    }

    /// [`Self::load`] with the exchange carrying `wanted` (`None`: the default BF16), as a precision plan's
    /// `tensor-parallel-exchange` entry asks; the examples that compare wires load each group so.
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn load_carrying(
        cards: &[Arc<Card>],
        path: &Path,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        wanted: Option<ExchangeWire>,
    ) -> R<Self> {
        let shape = Engine::shape_of(&GgufFile::open(path).map_err(fail)?)?;
        let wire = exchange::wire_for(cards.len(), wanted);
        let exchanges = exchange::flag_group(cards, exchange_capacity(&shape, &limits), wire)?;
        Self::load_over(cards, path, shape, limits, layers_limit, exchanges)
    }

    /// [`Self::load`] over exchanges already built for `cards`.
    fn load_over(
        cards: &[Arc<Card>],
        path: &Path,
        shape: EngineShape,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        exchanges: Vec<exchange::FlagExchange>,
    ) -> R<Self> {
        let plans = shard::plans(&shape, cards.len())?;
        let wire = exchanges
            .first()
            .map_or(exchange::ExchangeWire::F32, exchange::FlagExchange::wire);
        let ranks = std::thread::scope(|scope| {
            let loads: Vec<_> = cards
                .iter()
                .zip(&plans)
                .zip(exchanges)
                .map(|((card, plan), exchange)| {
                    scope.spawn(move || -> R<(Engine, u64)> {
                        let mut file = GgufFile::open(path).map_err(fail)?;
                        let rank = RankLoad {
                            card,
                            shape,
                            plan,
                            limits,
                            layers_limit,
                            kv_e4m3: false,
                        };
                        rank.build(&mut GgufSource(&mut file), exchange)
                    })
                })
                .collect();
            loads
                .into_iter()
                .map(|load| {
                    load.join()
                        .map_err(|_| EngineError("a rank's load panicked".into()))?
                })
                .collect::<R<Vec<(Engine, u64)>>>()
        })?;
        Ok(Self::of(shape, ranks, wire))
    }

    /// Builds the group over `cards` (rank `r` on `cards[r]`) from `source`, a whole model's weights (a GGUF file or a
    /// sealed resident arena): each rank in turn reads its shards of every tensor through [`shard::ShardSource`].
    /// `limits` and `layers_limit` as [`Engine::from_source`]. The exchange carries the wire [`exchange::wire_for`]
    /// answers for `wanted` (`None`: the default).
    ///
    /// # Errors
    /// A group the model does not divide into whole canonical pieces, a refused peer access, or what
    /// [`Engine::from_source`] refuses on any rank.
    pub(crate) fn from_source(
        cards: &[Arc<Card>],
        shape: EngineShape,
        source: &mut dyn WeightSource,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        wanted: Option<exchange::ExchangeWire>,
        kv_e4m3: bool,
    ) -> R<Self> {
        let plans = shard::plans(&shape, cards.len())?;
        let wire = exchange::wire_for(cards.len(), wanted);
        let exchanges = exchange::flag_group(cards, exchange_capacity(&shape, &limits), wire)?;
        let ranks = cards
            .iter()
            .zip(&plans)
            .zip(exchanges)
            .map(|((card, plan), exchange)| {
                let rank = RankLoad {
                    card,
                    shape,
                    plan,
                    limits,
                    layers_limit,
                    kv_e4m3,
                };
                rank.build(source, exchange)
            })
            .collect::<R<Vec<(Engine, u64)>>>()?;
        Ok(Self::of(shape, ranks, wire))
    }
}

impl<E: GroupRank> TensorGroup<E> {
    /// **Every rank, in rank order**, for a setting each rank takes on its own card (the suppressed tokens' mask, ABI 85).
    pub(crate) fn ranks_mut(&mut self) -> &mut [E] {
        &mut self.ranks
    }

    /// The group of `ranks` (each rank's engine and the weight bytes it read), whole model `shape`, carrying `wire`.
    fn of(shape: EngineShape, ranks: Vec<(E, u64)>, wire: exchange::ExchangeWire) -> Self {
        let (ranks, loaded): (Vec<E>, Vec<u64>) = ranks.into_iter().unzip();
        let fence = Fence::of_names(&ranks.iter().map(GroupRank::rank_name).collect::<Vec<_>>());
        Self {
            shape,
            ranks,
            loaded,
            wire,
            fence,
            pool: None,
            passes: E::Passes::default(),
        }
    }

    /// What the group's exchange carries between cards.
    #[must_use]
    pub(crate) const fn exchange_wire(&self) -> exchange::ExchangeWire {
        self.wire
    }

    /// Why the group is fenced, or `None` while it runs.
    #[must_use]
    pub fn fenced(&self) -> Option<String> {
        self.fence.get()
    }

    /// Refuses once the group is fenced.
    fn live(&self) -> R<()> {
        match self.fence.get() {
            Some(why) => Err(EngineError(why)),
            None => Ok(()),
        }
    }

    /// The whole model's shape.
    #[must_use]
    pub const fn shape(&self) -> &EngineShape {
        &self.shape
    }

    /// The group's size.
    #[must_use]
    pub fn ranks(&self) -> usize {
        self.ranks.len()
    }

    /// **The weight bytes each rank read of its source**, in rank order, each tensor once: the figure the shared
    /// residency rule answers for a rank when the load read every layer (the hybrid group's own-heads rule,
    /// [`rank_weight_bytes`]; the dense group's runs, [`dense_group`]).
    #[must_use]
    pub fn loaded_weight_bytes(&self) -> &[u64] {
        &self.loaded
    }

    /// Runs `call` on every rank, each on its rank's worker ([`pool::RankPool`], started with the group's first call),
    /// and returns once every card has finished: the calls that meet at the exchange must run together. A worker keeps
    /// its card's context current from one call to the next, so no call starts a thread or sets a context.
    ///
    /// **A failure fences the group.** When any rank fails, every card is first let finish what it queued (each of
    /// its waits ends by its budget), then each rank's stop record is read: the group is fenced with the first rank
    /// whose wait timed out (else the first stopped, else the first failure), named. Only a refusal every rank made
    /// alike, with every exchange whole and at one epoch, leaves the group running.
    ///
    /// # Errors
    /// A fenced group, or the failure.
    fn together<T: Send + 'static>(
        &mut self,
        call: impl Fn(&mut E) -> R<T> + Send + Sync + 'static,
    ) -> R<Vec<T>> {
        let answers = self.on_every_rank(call)?;
        self.settled(answers)
    }

    /// **Runs `call` on every rank as [`Self::together`] does, and answers each rank's answer as it came**, settling
    /// none: for a word whose caller reads one rank's failure itself (a draft's plan, which launches nothing that meets
    /// at the exchange). A rank worker that stopped fences the group.
    ///
    /// # Errors
    /// A fenced group, or a rank worker that stopped.
    fn on_every_rank<T: Send + 'static>(
        &mut self,
        call: impl Fn(&mut E) -> R<T> + Send + Sync + 'static,
    ) -> R<Vec<R<T>>> {
        self.live()?;
        let pool = match self.pool.take() {
            Some(pool) => pool,
            None => pool::RankPool::new(self.ranks.len())?,
        };
        let call: pool::RankCall<T, E> = Arc::new(call);
        let ran = pool.run(std::mem::take(&mut self.ranks), &call);
        self.ranks = ran.engines;
        if ran.stopped {
            for rank in &self.ranks {
                let _ = rank.drain();
            }
            return Err(EngineError(self.fence.set("a rank worker stopped")));
        }
        self.pool = Some(pool);
        Ok(ran.answers)
    }

    /// The ranks' answers of one call, or the group fenced as [`Self::together`] fences it when any failed.
    fn settled<T>(&mut self, answers: Vec<R<T>>) -> R<Vec<T>> {
        if answers.iter().all(Result::is_ok) {
            return answers.into_iter().collect();
        }
        for rank in &self.ranks {
            let _ = rank.drain();
        }
        let records: Vec<Option<StopRecord>> = self
            .ranks
            .iter()
            .map(|rank| rank.exchange_record().and_then(Result::ok))
            .collect();
        let failures: Vec<(usize, &EngineError)> = answers
            .iter()
            .enumerate()
            .filter_map(|(rank, answer)| answer.as_ref().err().map(|error| (rank, error)))
            .collect();
        let whole = records
            .iter()
            .all(|record| record.is_some_and(|record| !record.stopped()))
            && records
                .windows(2)
                .all(|pair| pair[0].map(|r| r.epoch) == pair[1].map(|r| r.epoch));
        let alike = failures.len() == self.ranks.len()
            && failures.iter().all(|(_, error)| error.0 == failures[0].1.0);
        if whole && alike {
            return Err(failures[0].1.clone());
        }
        let described = |pick: fn(&StopRecord) -> bool| {
            records.iter().enumerate().find_map(|(rank, record)| {
                record.filter(pick).and_then(|record| record.describe(rank))
            })
        };
        let why = described(StopRecord::timed_out)
            .or_else(|| described(StopRecord::stopped))
            .unwrap_or_else(|| format!("rank {} failed: {}", failures[0].0, failures[0].1));
        Err(EngineError(self.fence.set(&why)))
    }
}

impl TensorGroup<Engine> {
    /// The nodes of each rank's recorded decode graph of `m` rows ([`Engine::graph_nodes`]).
    #[must_use]
    pub fn graph_nodes(&self, m: u32) -> Vec<Option<usize>> {
        self.ranks.iter().map(|rank| rank.graph_nodes(m)).collect()
    }

    /// Writes seat `slot`'s block-table row on every rank ([`Engine::set_table_row`]).
    ///
    /// # Errors
    /// What [`Engine::set_table_row`] refuses.
    pub fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        self.live()?;
        // a rank's write maps nothing where its pools are whole (every group today: a group is never one-budget), so it
        // can refuse only its limits, which every rank shares: rank 0 refuses before anything is written
        if !self.ranks.iter().any(Engine::maps_pool) {
            return self
                .ranks
                .iter_mut()
                .try_for_each(|rank| rank.set_table_row(slot, row));
        }
        // every rank or none: a rank that refuses (its pool's map the card could not make) leaves the ranks before it as
        // they stood, their cells and the blocks they mapped given back, so a refusal takes nothing; a rank whose
        // restore fails is in a state nobody knows, and the group is fenced
        let mut marks: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| rank.table_row_mark(slot))
            .collect();
        let mut restore_failed = None;
        let written = all_or_none(
            &mut self.ranks,
            |rank| rank.set_table_row(slot, row),
            |rank, index| {
                if let Err(error) = rank.restore_table_row(slot, std::mem::take(&mut marks[index]))
                {
                    restore_failed.get_or_insert(error);
                }
            },
        );
        if let Some(error) = restore_failed {
            return Err(EngineError(self.fence.set(&format!(
                "a rank could not give back a refused table row: {error}"
            ))));
        }
        written
    }

    /// Zeroes seat `slot`'s recurrent state on every rank ([`Engine::reset_slot`]).
    ///
    /// # Errors
    /// What [`Engine::reset_slot`] refuses.
    pub fn reset_slot(&self, slot: usize) -> R<()> {
        self.live()?;
        // the state page on every rank or on none first, so a rank that cannot give one leaves no page taken on the ranks
        // before it; a zeroing that then fails is a driver refusal the group cannot answer for, and fences it
        self.acquire_state_page(slot)?;
        if let Err(error) = self.ranks.iter().try_for_each(|rank| rank.reset_slot(slot)) {
            return Err(EngineError(
                self.fence
                    .set(&format!("a rank could not zero a seat's state: {error}")),
            ));
        }
        Ok(())
    }

    /// Takes seat `slot`'s state page on every rank, or on none: ranks that gave are put back when one cannot.
    ///
    /// # Errors
    /// A fenced group, or the first rank's refusal ([`Engine::acquire_state_page`]).
    pub fn acquire_state_page(&self, slot: usize) -> R<()> {
        self.live()?;
        let held: Vec<bool> = self
            .ranks
            .iter()
            .map(|rank| rank.state_pages_missing(&[slot]) == 0)
            .collect();
        for (at, rank) in self.ranks.iter().enumerate() {
            if let Err(error) = rank.acquire_state_page(slot) {
                for (back, other) in self.ranks.iter().enumerate().take(at) {
                    if !held[back] {
                        other.release_state_page(slot);
                    }
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// How many of `seats` hold no state page yet (rank zero answers: every rank takes and gives together).
    #[must_use]
    pub fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.ranks
            .first()
            .map_or(seats.len(), |rank| rank.state_pages_missing(seats))
    }

    /// The pool's `(pages, free)` of rank zero.
    #[must_use]
    pub fn state_pages_free(&self) -> (usize, usize) {
        self.ranks.first().map_or((0, 0), Engine::state_pages_free)
    }

    /// The bytes one state page costs over every rank.
    #[must_use]
    pub fn state_page_bytes(&self) -> u64 {
        self.ranks
            .iter()
            .map(|rank| rank.snapshot_page_bytes())
            .sum()
    }

    /// Gives seat `slot`'s recurrent state page back on every rank ([`Engine::release_state_page`]).
    pub fn release_state_page(&self, slot: usize) {
        for rank in &self.ranks {
            rank.release_state_page(slot);
        }
    }

    /// One step of every rank, each on its rank's worker ([`Engine::step`]); returns once every card has finished.
    ///
    /// # Errors
    /// A fenced group, or the first rank's refusal; a step that fails part-way on any rank fences the group (see
    /// [`Self::together`]).
    pub fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        self.choose_pass(rows.iter().map(|row| (row.slot, Some(row.position))));
        let rows: Arc<[StepRow]> = rows.into();
        self.together(move |rank| rank.step(&rows, per_seat))
            .map(drop)
    }

    /// **A decode step and the greedy picks of its rows in one call to every rank** ([`Engine::step_picks`]): what
    /// [`Self::step`] and [`Self::greedy_picks`] answer, joined as it joins them, with one hand-over to each rank's
    /// worker and one wait on each card where the two calls take two.
    ///
    /// # Errors
    /// As [`Self::step`] and [`Self::greedy_picks`].
    pub fn step_picks(&mut self, rows: &[StepRow]) -> R<Vec<[u32; 4]>> {
        self.live()?;
        self.choose_pass(rows.iter().map(|row| (row.slot, Some(row.position))));
        let count = rows.len();
        let rows: Arc<[StepRow]> = rows.into();
        let picks = self.together(move |rank| rank.step_picks(&rows))?;
        let bases = self.pick_bases();
        Ok(crate::emitter::kernels::greedy_pick::join_picks(
            &picks, &bases, count,
        ))
    }

    /// The first column of each rank's block of the vocabulary.
    fn pick_bases(&self) -> Vec<u32> {
        self.ranks
            .iter()
            .scan(0u32, |base, rank| {
                let here = *base;
                *base += rank.head_rows();
                Some(here)
            })
            .collect()
    }

    /// [`Self::step`] for a prompt chunk that decides nothing ([`Engine::step_headless`] on every rank): no rank runs
    /// its rows of the vocabulary head.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        self.choose_pass(rows.iter().map(|row| (row.slot, Some(row.position))));
        let rows: Arc<[StepRow]> = rows.into();
        self.together(move |rank| rank.step_headless(&rows, per_seat))
            .map(drop)
    }

    /// [`Engine::step_prompt`] on every rank: a prompt chunk of `per_seat` rows a seat, `headless` when none of its
    /// rows is read; with the half-probability attention on, every row of it takes that attention.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_prompt(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
        self.choose_pass(rows.iter().map(|row| (row.slot, Some(row.position))));
        let rows: Arc<[StepRow]> = rows.into();
        self.together(move |rank| rank.step_prompt(&rows, per_seat, headless))
            .map(drop)
    }

    /// [`Engine::prepare_images`] on every rank.
    ///
    /// # Errors
    /// The first rank's refusal.
    pub fn prepare_images(&mut self) -> R<()> {
        self.live()?;
        self.ranks.iter_mut().try_for_each(Engine::prepare_images)
    }

    /// [`Engine::set_pass_images`] on every rank: each rank embeds the whole pass, so each takes the same rows and ids.
    ///
    /// # Errors
    /// The first rank's refusal; a rank that took the rows before it keeps them until the next pass or `None`.
    pub fn set_pass_images(&mut self, pass: Option<crate::engine::PassImages>) -> R<()> {
        self.live()?;
        let set = self
            .ranks
            .iter_mut()
            .try_for_each(|rank| rank.set_pass_images(pass.clone()));
        if set.is_err() {
            // ranks that took the rows before the refusing one hand them back
            for rank in &mut self.ranks {
                let _ = rank.set_pass_images(None);
            }
        }
        set
    }

    /// [`Engine::set_half_prompt_attention`] on every rank (each runs its keys in fixed splits).
    ///
    /// # Errors
    /// The first rank's refusal; ranks turned on before it stay on, so a refusal is followed by `false`.
    pub fn set_half_prompt_attention(&mut self, on: bool) -> R<()> {
        self.live()?;
        self.ranks
            .iter_mut()
            .try_for_each(|rank| rank.set_half_prompt_attention(on))
    }

    /// Whether every rank takes the half-probability attention (the one-row tensor-core attention, or the prompt kernel
    /// turned on) for every row.
    #[must_use]
    pub fn half_prompt_attention(&self) -> bool {
        self.ranks.iter().all(Engine::half_prompt_attention)
    }

    /// The width the ranks' split attention kernels accumulate in (the ranks agree); `None` without split attention.
    #[must_use]
    pub fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        let first = self.ranks.first()?.split_accumulate()?;
        self.ranks
            .iter()
            .all(|rank| rank.split_accumulate() == Some(first))
            .then_some(first)
    }

    /// The logits of row `row` of the last step: every rank's rows of the vocabulary, in rank order.
    ///
    /// # Errors
    /// A row outside the limits or a driver refusal.
    pub fn logits(&self, row: usize) -> R<Vec<f32>> {
        self.live()?;
        let mut logits = Vec::with_capacity(self.shape.vocabulary as usize);
        for rank in &self.ranks {
            logits.extend(rank.logits(row)?);
        }
        Ok(logits)
    }

    /// **The logits of the first `into.len()` rows of the last step**, row `j` into `into[j]` (one vocabulary wide),
    /// what [`Self::logits`]`(j)` answers bit for bit: each rank, on its own thread, copies its block of every row
    /// once into its page-locked buffer and writes it into its columns of each destination ([`Engine::logits_into`]),
    /// the group's [`crate::engine::LOGITS_COPY_THREADS`] host copiers shared out over the ranks.
    ///
    /// # Errors
    /// A fenced group, a destination of another width than the vocabulary, or a rank's refusal.
    pub fn logits_into(&mut self, into: &mut [&mut [f32]]) -> R<()> {
        self.live()?;
        let vocabulary = self.shape.vocabulary as usize;
        if into.iter().any(|row| row.len() != vocabulary) {
            return Err(EngineError(format!(
                "a logits destination that is not {vocabulary} wide"
            )));
        }
        let widths: Vec<usize> = self
            .ranks
            .iter()
            .map(|rank| rank.head_rows() as usize)
            .collect();
        if widths.iter().sum::<usize>() != vocabulary {
            return Err(EngineError(
                "the ranks' head rows do not cover the vocabulary".into(),
            ));
        }
        let copiers = (crate::engine::LOGITS_COPY_THREADS / self.ranks.len()).max(1);
        let mut parts: Vec<Vec<&mut [f32]>> = widths
            .iter()
            .map(|_| Vec::with_capacity(into.len()))
            .collect();
        for row in into.iter_mut() {
            let mut rest: &mut [f32] = row;
            for (part, &width) in parts.iter_mut().zip(&widths) {
                let (columns, after) = rest.split_at_mut(width);
                part.push(columns);
                rest = after;
            }
        }
        std::thread::scope(|scope| {
            let runs: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(parts.iter_mut())
                .map(|(rank, part)| scope.spawn(move || rank.logits_into(part, copiers)))
                .collect();
            runs.into_iter().try_for_each(|run| {
                run.join()
                    .map_err(|_| EngineError("a rank's logits copy panicked".into()))?
            })
        })
    }

    /// [`Engine::admit_group_origin`] of the group's prompt runs (every rank holds the same layers, so rank 0 answers
    /// for all).
    ///
    /// # Errors
    /// The first start off a group origin, named.
    pub fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        self.ranks.first().map_or(Ok(()), |rank| {
            rank.admit_group_origin(firsts.iter().copied())
        })
    }

    /// Whether every rank can run a mixed pass ([`Engine::step_runs`]): no drafter attached and the exact prompt
    /// attention.
    #[must_use]
    pub fn mixed_pass(&self) -> bool {
        self.ranks
            .iter()
            .all(|rank| !rank.has_drafter() && !rank.half_prompt_attention())
    }

    /// [`Engine::step_runs`] on every rank, together (its products meet at the exchange): the same runs and head rows
    /// on every rank, each rank folding its own heads into its own state; [`Self::logits`]`(j)` answers the `j`-th
    /// head row. Every rank refuses the same runs before any launch.
    ///
    /// # Errors
    /// The first rank's refusal; a driver refusal part-way leaves the group unusable.
    pub fn step_runs(&mut self, runs: &[crate::engine::MixedRun<'_>], head_rows: &[u32]) -> R<()> {
        self.choose_pass(runs.iter().map(|run| (run.slot, Some(run.first))));
        // every rank reads the same runs: their tokens are copied once for the ranks' workers
        let owned: Arc<[OwnedRun]> = runs
            .iter()
            .map(|run| OwnedRun {
                slot: run.slot,
                first: run.first,
                tokens: run.tokens.to_vec(),
                decode: run.decode,
            })
            .collect();
        let head_rows: Arc<[u32]> = head_rows.into();
        self.together(move |rank| {
            let runs: Vec<crate::engine::MixedRun<'_>> = owned
                .iter()
                .map(|run| crate::engine::MixedRun {
                    slot: run.slot,
                    first: run.first,
                    tokens: &run.tokens,
                    decode: run.decode,
                })
                .collect();
            rank.step_runs(&runs, &head_rows)
        })
        .map(drop)
    }

    /// **The greedy pick of each of the first `rows` rows of the last step** (ABI 32 group 33) as the four words of
    /// `GreedyPickRepr`, what the pick rule gives the whole row of [`Self::logits`] bit for bit: each rank picks
    /// its own columns of every row on its card ([`Engine::greedy_picks`]), and the group joins them in rank order
    /// (the ranks hold consecutive columns): the largest value, the first rank to hold it, so the lowest index among
    /// equals; the candidates add. No row of logits crosses.
    ///
    /// # Errors
    /// A fenced group, or a rank's refusal.
    pub fn greedy_picks(&mut self, rows: usize) -> R<Vec<[u32; 4]>> {
        let picks = self.together(move |rank| rank.greedy_picks(rows))?;
        Ok(crate::emitter::kernels::greedy_pick::join_picks(
            &picks,
            &self.pick_bases(),
            rows,
        ))
    }

    /// **The sampled pick of each listed row of the last step** (ABI 45 group 42), `(row, parameters)` each, rows
    /// ascending: no card holds a whole row, so the rows are read whole (each rank its columns) and drawn by rank zero's
    /// card, [`SAMPLED_LENT_ROWS`] at a time; each record is `SampledPickRepr::of_row` of the row, bit for bit, and
    /// the same whichever rank draws it. `None` when rank zero has no room for the rows (the caller draws on the
    /// host).
    ///
    /// # Errors
    /// A fenced group, rows not ascending, or a rank's refusal.
    pub fn sampled_picks(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> R<Option<Vec<[u32; 4]>>> {
        self.live()?;
        if picks.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(EngineError("sampled rows that are not ascending".into()));
        }
        let vocabulary = self.shape.vocabulary as usize;
        let at_once = picks.len().min(SAMPLED_LENT_ROWS);
        let Some(first) = self.ranks.first_mut() else {
            return Err(EngineError("a group without ranks".into()));
        };
        if first.reserve_sampled_rows(at_once, vocabulary).is_err() {
            return Ok(None);
        }
        let mut records = Vec::with_capacity(picks.len());
        for chunk in picks.chunks(SAMPLED_LENT_ROWS) {
            let wanted: Vec<usize> = chunk.iter().map(|(row, _)| *row as usize).collect();
            let mut whole: Vec<Vec<f32>> = chunk.iter().map(|_| vec![0.0; vocabulary]).collect();
            {
                let mut slots: Vec<&mut [f32]> = whole.iter_mut().map(Vec::as_mut_slice).collect();
                self.logits_rows_into(&wanted, &mut slots)?;
            }
            let rows: Vec<&[f32]> = whole.iter().map(Vec::as_slice).collect();
            let params: Vec<SamplingParamsRepr> = chunk.iter().map(|(_, entry)| *entry).collect();
            let Some(first) = self.ranks.first_mut() else {
                return Err(EngineError("a group without ranks".into()));
            };
            records.extend(first.sampled_picks_of_rows(&rows, &params)?);
        }
        Ok(Some(records))
    }

    /// [`Engine::logits_rows_into`] over the group: the listed rows into whole-vocabulary destinations, each rank
    /// writing its columns.
    ///
    /// # Errors
    /// A fenced group, a destination of another width than the vocabulary, or a rank's refusal.
    pub fn logits_rows_into(&mut self, wanted: &[usize], into: &mut [&mut [f32]]) -> R<()> {
        self.live()?;
        let vocabulary = self.shape.vocabulary as usize;
        if into.iter().any(|row| row.len() != vocabulary) {
            return Err(EngineError(format!(
                "a logits destination that is not {vocabulary} wide"
            )));
        }
        let widths: Vec<usize> = self
            .ranks
            .iter()
            .map(|rank| rank.head_rows() as usize)
            .collect();
        if widths.iter().sum::<usize>() != vocabulary {
            return Err(EngineError(
                "the ranks' head rows do not cover the vocabulary".into(),
            ));
        }
        let copiers = (crate::engine::LOGITS_COPY_THREADS / self.ranks.len()).max(1);
        let mut parts: Vec<Vec<&mut [f32]>> = widths
            .iter()
            .map(|_| Vec::with_capacity(into.len()))
            .collect();
        for row in into.iter_mut() {
            let mut rest: &mut [f32] = row;
            for (part, &width) in parts.iter_mut().zip(&widths) {
                let (columns, after) = rest.split_at_mut(width);
                part.push(columns);
                rest = after;
            }
        }
        std::thread::scope(|scope| {
            let runs: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(parts.iter_mut())
                .map(|(rank, part)| {
                    scope.spawn(move || rank.logits_rows_into(wanted, part, copiers))
                })
                .collect();
            runs.into_iter().try_for_each(|run| {
                run.join()
                    .map_err(|_| EngineError("a rank's logits copy panicked".into()))?
            })
        })
    }

    /// [`Engine::record_decode_graphs`] on every rank, each on its rank's worker (a recording runs nothing, so the ranks
    /// need not meet); answers the counts rank zero recorded.
    ///
    /// # Errors
    /// A fenced group, or the first rank's refusal.
    pub fn record_decode_graphs(&mut self, rows: usize) -> R<usize> {
        self.together(move |rank| rank.record_decode_graphs(rows))
            .map(|counts| counts.first().copied().unwrap_or(0))
    }

    /// Rank `rank`'s engine shape: the whole model's with its own heads and feed-forward width.
    ///
    /// # Errors
    /// A rank outside the group.
    pub fn rank_shape(&self, rank: usize) -> R<EngineShape> {
        self.ranks
            .get(rank)
            .map(|engine| *engine.shape())
            .ok_or_else(|| {
                EngineError(format!("no rank {rank} in a group of {}", self.ranks.len()))
            })
    }

    /// The bytes of one seat's snapshot page: every rank's, in rank order (a rank holds its value heads' state).
    #[must_use]
    pub fn snapshot_page_bytes(&self) -> u64 {
        self.ranks.iter().map(Engine::snapshot_page_bytes).sum()
    }

    /// Seat `slot`'s recurrent state and window on every rank, in rank order.
    ///
    /// # Errors
    /// What [`Engine::snapshot_slot`] refuses.
    pub fn snapshot_slot(&self, slot: usize) -> R<Vec<u8>> {
        self.live()?;
        let mut page =
            Vec::with_capacity(usize::try_from(self.snapshot_page_bytes()).map_err(fail)?);
        for rank in &self.ranks {
            page.extend(rank.snapshot_slot(slot)?);
        }
        Ok(page)
    }

    /// The bytes `offset..offset + window.len()` of [`Self::snapshot_slot`]'s page, read straight from the ranks that
    /// hold them ([`Engine::snapshot_slot_window`]), in rank order.
    ///
    /// # Errors
    /// A window past the page, or what [`Engine::snapshot_slot_window`] refuses.
    pub fn snapshot_slot_window(&self, slot: usize, offset: usize, window: &mut [u8]) -> R<()> {
        self.live()?;
        let parts = self
            .ranks
            .iter()
            .map(|rank| usize::try_from(rank.snapshot_page_bytes()).map_err(fail))
            .collect::<R<Vec<usize>>>()?;
        crate::engine::read_page_window(&parts, offset, window, |rank, from, into| {
            self.ranks[rank].snapshot_slot_window(slot, from, into)
        })
    }

    /// Whether every rank keeps the staging of the snapshots inside a wide prompt pass and no drafter is attached (a
    /// group with a drafter answers a miss: the drafter's context is not in a rank's interior page).
    #[must_use]
    pub fn interior_snapshots(&self) -> bool {
        !self.ranks.is_empty()
            && self
                .ranks
                .iter()
                .all(|rank| rank.interior_snapshots() && !rank.has_dflash())
    }

    /// The rows from the first row of the last prompt pass to the boundary at absolute `position` of seat `slot`
    /// ([`Engine::interior_rows`]), when every rank holds that boundary and they agree.
    #[must_use]
    pub fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
        if !self.interior_snapshots() {
            return None;
        }
        let first = self.ranks.first()?.interior_rows(slot, position)?;
        self.ranks
            .iter()
            .all(|rank| rank.interior_rows(slot, position) == Some(first))
            .then_some(first)
    }

    /// The boundary `rows` into the last prompt pass of seat `slot`: every rank's interior page, in rank order, the
    /// layout of [`Self::snapshot_slot`].
    ///
    /// # Errors
    /// A fenced group, or what [`Engine::snapshot_interior`] refuses.
    pub fn snapshot_interior(&self, slot: usize, rows: u32) -> R<Vec<u8>> {
        self.live()?;
        if !self.interior_snapshots() {
            return Err(EngineError(
                "this group keeps no snapshots inside a pass".into(),
            ));
        }
        let mut page =
            Vec::with_capacity(usize::try_from(self.snapshot_page_bytes()).map_err(fail)?);
        for rank in &self.ranks {
            page.extend(rank.snapshot_interior(slot, rows)?);
        }
        Ok(page)
    }

    /// [`Self::snapshot_interior`] without waiting, as [`Self::snapshot_slot_async`] is to [`Self::snapshot_slot`].
    ///
    /// # Errors
    /// A fenced group, a buffer of another size than the page, or what [`Engine::snapshot_interior_async`] refuses.
    pub fn snapshot_interior_async(
        &self,
        slot: usize,
        rows: u32,
        pinned: &PinnedBuffer,
    ) -> R<GroupSnapshotCopy> {
        self.live()?;
        if !self.interior_snapshots() || pinned.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(
                "this group keeps no snapshots inside a pass, or the pinned page is not its page"
                    .into(),
            ));
        }
        let mut events = Vec::with_capacity(self.ranks.len());
        let mut at = 0usize;
        for rank in &self.ranks {
            match rank.snapshot_interior_async(slot, rows, pinned, at) {
                Ok(event) => events.push(event),
                Err(error) => {
                    for rank in &self.ranks {
                        let _ = rank.drain();
                    }
                    return Err(error);
                }
            }
            at += usize::try_from(rank.snapshot_page_bytes()).map_err(fail)?;
        }
        Ok(GroupSnapshotCopy {
            events,
            fence: self.fence.clone(),
            budget: Duration::from_nanos(exchange::wait_budget()),
            what: "snapshot copy",
        })
    }

    /// A page-locked host page of [`Self::snapshot_page_bytes`], allocated through rank zero's card and pinned for
    /// every rank's context, for [`Self::snapshot_slot_async`].
    ///
    /// # Errors
    /// A driver refusal.
    pub fn pinned_page(&self) -> R<PinnedBuffer> {
        let bytes = usize::try_from(self.snapshot_page_bytes()).map_err(fail)?;
        self.ranks
            .first()
            .ok_or_else(|| EngineError("a group of no ranks".into()))?
            .pinned_page(bytes)
    }

    /// What allocates [`Self::pinned_page`]'s pages, from any thread.
    ///
    /// # Errors
    /// A group of no ranks.
    pub fn pinned_page_maker(&self) -> R<crate::driver::PinnedPageMaker> {
        let bytes = usize::try_from(self.snapshot_page_bytes()).map_err(fail)?;
        Ok(self
            .ranks
            .first()
            .ok_or_else(|| EngineError("a group of no ranks".into()))?
            .pinned_page_maker(bytes))
    }

    /// [`Self::snapshot_slot`] without waiting: each rank queues its copies of seat `slot` into its part of `pinned`
    /// (rank order, the synchronous page's layout byte for byte) on its own stream, behind the work already queued
    /// there, and records an event after them. The page is the state at this call whatever is queued after it; it is
    /// whole once [`GroupSnapshotCopy::wait`] answers. On a refusal every rank's stream is drained first, so nothing
    /// is left writing into `pinned`.
    ///
    /// # Errors
    /// A fenced group, a buffer of another size than the page, or what [`Engine::snapshot_slot_async`] refuses.
    pub fn snapshot_slot_async(&self, slot: usize, pinned: &PinnedBuffer) -> R<GroupSnapshotCopy> {
        self.live()?;
        if pinned.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(format!(
                "a pinned page of {} bytes for a group whose page is {}",
                pinned.len(),
                self.snapshot_page_bytes()
            )));
        }
        let mut events = Vec::with_capacity(self.ranks.len());
        let mut at = 0usize;
        for rank in &self.ranks {
            match rank.snapshot_slot_async(slot, pinned, at) {
                Ok(event) => events.push(event),
                Err(error) => {
                    for rank in &self.ranks {
                        let _ = rank.drain();
                    }
                    return Err(error);
                }
            }
            at += usize::try_from(rank.snapshot_page_bytes()).map_err(fail)?;
        }
        Ok(GroupSnapshotCopy {
            events,
            fence: self.fence.clone(),
            budget: Duration::from_nanos(exchange::wait_budget()),
            what: "snapshot copy",
        })
    }

    /// Writes a page [`Self::snapshot_slot`] read into seat `slot`, each rank its own part.
    ///
    /// # Errors
    /// A page of another size, or what [`Engine::restore_slot`] refuses.
    pub fn restore_slot(&self, slot: usize, page: &[u8]) -> R<()> {
        self.live()?;
        if page.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(format!(
                "a snapshot page of {} bytes for a group whose page is {}",
                page.len(),
                self.snapshot_page_bytes()
            )));
        }
        let mut at = 0;
        for rank in &self.ranks {
            let len = usize::try_from(rank.snapshot_page_bytes()).map_err(fail)?;
            rank.restore_slot(slot, &page[at..at + len])?;
            at += len;
        }
        Ok(())
    }

    /// [`Self::restore_slot`] without waiting: each rank queues its copies of its part of `pinned` (rank order, the
    /// page's layout) into seat `slot` on its own stream, behind the work already queued there, and records an event
    /// after them; the ranks' copies run at once, each on its own link. Every step queued after this call reads the
    /// restored state on every rank, so nothing waits here; `pinned` must stay allocated and unwritten until
    /// [`GroupSnapshotCopy::wait`] answers (a rank's copy that fails or outlives the budget fences the group, named).
    /// On a refusal every rank's stream is drained first, so nothing is left reading `pinned`.
    ///
    /// # Errors
    /// A fenced group, a buffer of another size than the page, or what [`Engine::restore_slot_async`] refuses.
    pub fn restore_slot_async(&self, slot: usize, pinned: &PinnedBuffer) -> R<GroupSnapshotCopy> {
        self.live()?;
        if pinned.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(format!(
                "a pinned page of {} bytes for a group whose page is {}",
                pinned.len(),
                self.snapshot_page_bytes()
            )));
        }
        let mut events = Vec::with_capacity(self.ranks.len());
        let mut at = 0usize;
        for rank in &self.ranks {
            match rank.restore_slot_async(slot, pinned, at) {
                Ok(event) => events.push(event),
                Err(error) => {
                    for rank in &self.ranks {
                        let _ = rank.drain();
                    }
                    return Err(error);
                }
            }
            at += usize::try_from(rank.snapshot_page_bytes()).map_err(fail)?;
        }
        Ok(GroupSnapshotCopy {
            events,
            fence: self.fence.clone(),
            budget: Duration::from_nanos(exchange::wait_budget()),
            what: "snapshot restore",
        })
    }

    /// [`Engine::enable_verify`] on every rank.
    ///
    /// # Errors
    /// The first rank's refusal.
    pub fn enable_verify(&mut self, lanes: usize) -> R<()> {
        self.together(move |rank| rank.enable_verify(lanes))
            .map(drop)
    }

    /// The bytes one pool block of one cached layer takes on each rank, keys and values ([`Engine::pool_block_bytes_per_layer`]).
    #[must_use]
    pub fn rank_pool_block_bytes(&self) -> Vec<u64> {
        self.ranks
            .iter()
            .map(Engine::pool_block_bytes_per_layer)
            .collect()
    }

    /// [`Engine::hold_ring_to_splits`] on every rank, rings of `splits` splits and row groups of `part_rows` rows.
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(crate) fn hold_rings_to_splits(&mut self, splits: u32, part_rows: u32) -> R<()> {
        self.ranks
            .iter_mut()
            .try_for_each(|rank| rank.hold_ring_to_splits(splits, part_rows))
    }

    /// The registered host bytes of every rank's streamed store, summed (zero for a group that does not stream).
    pub(crate) fn streamed_host_capacity(&self) -> u64 {
        self.ranks.iter().map(Engine::streamed_host_capacity).sum()
    }

    /// The host bytes every rank's store has registered now, summed.
    #[cfg(test)]
    pub(crate) fn streamed_host_bytes(&self) -> u64 {
        self.ranks.iter().map(Engine::streamed_host_bytes).sum()
    }

    /// The host store slots every rank's reservation registered ([`Engine::store_slots`], the fewest of any rank).
    pub(crate) fn store_slots(&self) -> usize {
        self.ranks
            .iter()
            .map(Engine::store_slots)
            .min()
            .unwrap_or(0)
    }

    /// [`Engine::split_blocks_at`] of rank 0 (every rank holds as many key heads).
    ///
    /// # Errors
    /// A group of no rank or a card without kernels.
    pub(crate) fn split_blocks_at(&self, len: usize) -> R<usize> {
        self.ranks
            .first()
            .ok_or_else(|| EngineError("a group of no rank".into()))?
            .split_blocks_at(len)
    }

    /// The cached (attention) layers every rank holds ([`Engine::cached_layers`]).
    #[must_use]
    pub fn cached_layers(&self) -> usize {
        self.ranks.first().map_or(0, Engine::cached_layers)
    }

    /// [`Engine::enable_streaming`] on every rank: the same block ids past every rank's pool live in each rank's own host
    /// store. **Call before the first step.**
    ///
    /// # Errors
    /// The first rank's refusal (the ranks before it stream; the caller gives the group up).
    pub(crate) fn enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
    ) -> R<()> {
        for rank in &mut self.ranks {
            rank.enable_streaming(total_blocks, ring_slots, part_rows, true)?;
        }
        Ok(())
    }

    /// [`Engine::spill_blocks`] on every rank: the group's one table spilled the same blocks on every rank, and each rank
    /// copies its own heads' bytes.
    ///
    /// # Errors
    /// The first rank's refusal.
    pub(crate) fn spill_blocks(&mut self, moves: &[(u32, u32)]) -> R<()> {
        for rank in &mut self.ranks {
            rank.spill_blocks(moves)?;
        }
        Ok(())
    }

    /// [`Engine::verify_step`] on every rank, together (its products meet at the exchange); every rank refuses the
    /// same runs before any launch.
    ///
    /// # Errors
    /// The first rank's refusal; a driver refusal part-way leaves the group unusable.
    pub fn verify_step(&mut self, runs: &[SpeculativeRun]) -> R<()> {
        self.choose_pass(runs.iter().map(|run| (run.slot, None)));
        let runs: Arc<[SpeculativeRun]> = runs.into();
        self.together(move |rank| rank.verify_step(&runs)).map(drop)
    }

    /// [`Engine::commit_verified`] on every rank (a rank replays its own value heads' recurrence).
    ///
    /// # Errors
    /// The first rank's refusal.
    pub fn commit_verified(&mut self, commits: &[(u32, usize)]) -> R<()> {
        let commits: Arc<[(u32, usize)]> = commits.into();
        self.together(move |rank| rank.commit_verified(&commits))
            .map(drop)
    }

    /// [`Engine::cancel_verify`] on every rank.
    pub fn cancel_verify(&mut self, slot: u32) {
        for rank in &mut self.ranks {
            rank.cancel_verify(slot);
        }
    }

    /// **Attaches the DFlash drafter to the group, split over its ranks** ([`crate::engine::DrafterShare`]): every rank
    /// holds its query heads, the key heads they read (and its ring of them), its steps of the feed-forward, and the
    /// parts every rank needs whole (the context projection, the convolutions' coefficient projections, the selector's
    /// projection, the vectors); a layer's output and down products are added over the ranks by the group's exchange.
    /// Rank 0 keeps the selector's codebooks and walks the paths. Every rank follows the residual the target's pass left
    /// (the same on every rank after the all-reduce) into its own ring, and every rank applies its block of the target's
    /// head to the proposal rows it computed itself. A step whose seats are few ([`crate::engine::dflash_follow_seats`]
    /// live at most) runs the drafter's pass on every rank (the whole residual on each card, no padding to a recorded
    /// count, the decode graphs of that pass recorded here); a step of more seats runs the plain pass and the drafter
    /// follows nothing. Every rank's pool keeps the rings the poorest rank made, so the ranks hold one ring state.
    ///
    /// # Errors
    /// A fenced group, a drafter cut for another model or one that does not divide over the group (refused by every
    /// rank's checks before the drafter the group has is given up, so a refusal has no effect); a driver refusal while
    /// attaching leaves the group without a drafter.
    pub fn attach_dflash(&mut self, shape: &DFlashShape, image: &[u8]) -> R<()> {
        self.live()?;
        let ranks = self.ranks.len();
        let shares = (0..ranks)
            .map(|rank| crate::engine::DrafterShare::of(shape, rank, ranks))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                EngineError(format!(
                    "the drafter's {} query heads, {} key heads and {}-wide feed-forward do not divide over {ranks} cards",
                    shape.heads, shape.kv_heads, shape.hidden_dim
                ))
            })?;
        // every check of every rank before the drafter the group has is given up: a refusal has no effect
        for rank in &self.ranks {
            rank.check_dflash(shape, Some(image))?;
        }
        self.detach_dflash();
        for rank in &mut self.ranks {
            rank.join_group_drafting(true);
            rank.set_capture_layers(&shape.target_layers);
        }
        let attached = (|| -> R<()> {
            for (index, (rank, share)) in self.ranks.iter_mut().zip(&shares).enumerate() {
                // the drafter's pass's widths record at their first use, each rank's apart from its plain pass's
                rank.attach_dflash_share(shape, image, share, index == 0)?;
            }
            let rings = self
                .ranks
                .iter()
                .map(Engine::dflash_pool_rings_held)
                .min()
                .unwrap_or(0);
            for rank in &mut self.ranks {
                rank.dflash_keep_pool_rings(rings);
            }
            Ok(())
        })();
        if attached.is_err() {
            self.detach_dflash();
        } else {
            self.passes.drafting = true;
            self.passes.seen = vec![0; self.ranks.first().map_or(0, Engine::seat_limit)];
        }
        attached
    }

    /// Tells the group how many requests the host has admitted: the drafter's pass is chosen by the larger of this and
    /// the seats seen in the last steps.
    pub fn set_admitted(&mut self, admitted: usize) {
        self.passes.admitted = admitted;
    }

    /// Takes the drafter away from every rank.
    pub fn detach_dflash(&mut self) {
        self.passes.drafting = false;
        for rank in &mut self.ranks {
            rank.detach_dflash();
            rank.join_group_drafting(false);
        }
    }

    /// Forces the drafter's pass (`Some(true)`) or the plain pass (`Some(false)`) for every following step of a group
    /// with a drafter attached, whatever the seats, or gives the choice back to the group (`None`). For the pass
    /// invariance check only.
    pub fn force_pass(&mut self, pass: Option<bool>) {
        self.passes.forced_pass = pass;
    }

    /// Turns the drafter's follow staging on every rank on or off, the staged steps applied first (a check's switch).
    ///
    /// # Errors
    /// A driver refusal applying the staged steps.
    pub fn dflash_set_follow_deferral(&mut self, on: bool) -> R<()> {
        for rank in &mut self.ranks {
            rank.dflash_set_follow_deferral(on)?;
        }
        Ok(())
    }

    /// The drafter's context of `slot` as every rank would export its share of it (the staged steps applied first), in
    /// rank order, for a check.
    ///
    /// # Errors
    /// No drafter or a driver refusal.
    pub fn dflash_context_export(&self, slot: usize) -> R<Vec<u8>> {
        let mut sections = Vec::new();
        for rank in &self.ranks {
            sections.extend(rank.dflash_context_export(slot)?);
        }
        Ok(sections)
    }

    /// The decode steps' rows still staged for the drafter's rings on rank 0 (every rank stages alike), for a check.
    #[must_use]
    pub fn dflash_staged_rows(&self) -> usize {
        self.ranks.first().map_or(0, Engine::dflash_staged_rows)
    }

    /// Whether the last step ran the drafter's pass.
    #[must_use]
    pub fn last_pass_is_drafter(&self) -> bool {
        self.passes.last_pass
    }

    /// **Chooses the pass of the next step on every rank** from the seats it names: the drafter's pass while at most
    /// [`crate::engine::dflash_follow_seats`] seats have been in the last [`DRAFTING_WINDOW`] steps, the plain pass otherwise (many seats
    /// run mostly plain rounds, and the drafter's pass costs them the reduction by rows).
    ///
    /// Scheduling only: every choice is expected to give the same bits for a row, checked bitwise by
    /// `examples/dflash_pass_check.rs` (registered in `scripts/nvidia-row-invariance.sh`).
    fn choose_pass(&mut self, rows: impl Iterator<Item = (u32, Option<u32>)>) {
        if !self.passes.drafting {
            return;
        }
        self.passes.ticks += 1;
        let (mut followable, mut any) = (true, false);
        for (slot, position) in rows {
            any = true;
            // a seat's first row stands for its run
            let stamped = self.passes.seen.get(slot as usize) == Some(&self.passes.ticks);
            if let Some(seen) = self.passes.seen.get_mut(slot as usize) {
                *seen = self.passes.ticks;
            }
            if stamped {
                continue;
            }
            // a step with a seat the drafter cannot follow (its context was dropped while many were live) takes the
            // plain pass, so that the seats it does follow are not drafted for beside others that are not
            followable &= self
                .ranks
                .first()
                .is_some_and(|rank| rank.dflash_followable(slot as usize, position));
        }
        // the requests the host admitted count at once, as they are seated, not as their first steps arrive
        let live = self
            .passes
            .seen
            .iter()
            .filter(|at| **at != 0 && self.passes.ticks - **at < DRAFTING_WINDOW)
            .count()
            .max(self.passes.admitted);
        // a decode step turning its rotary at shifted positions runs graphs of its own: the plain pass
        let on = any
            && self.passes.forced_pass.unwrap_or(
                live <= crate::engine::dflash_follow_seats()
                    && followable
                    && !self.ranks.iter().any(Engine::rope_shifted),
            );
        self.passes.last_pass = on;
        for rank in &mut self.ranks {
            rank.set_drafter_pass(on);
        }
    }

    /// The residual rows rank 0 captured for the drafter in the last pass ([`Engine::dflash_capture_read`]).
    ///
    /// # Errors
    /// No drafter or a driver refusal.
    pub fn dflash_capture_read(&self, rows: usize) -> R<Vec<u8>> {
        self.ranks
            .first()
            .ok_or("a group of no rank")?
            .dflash_capture_read(rows)
    }

    /// Whether the drafter's context reaches `positions` on seat `slot` on every rank.
    #[must_use]
    pub fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        !self.ranks.is_empty()
            && self
                .ranks
                .iter()
                .all(|rank| rank.dflash_can_draft(slot, positions))
    }

    /// The most proposals one draft carries (zero without a drafter).
    #[must_use]
    pub fn dflash_block(&self) -> usize {
        self.ranks.first().map_or(0, Engine::dflash_block)
    }

    /// [`Engine::dflash_start_at`] on every rank.
    pub fn dflash_start_at(&mut self, slot: usize, position: usize) {
        for rank in &mut self.ranks {
            rank.dflash_start_at(slot, position);
        }
    }

    /// [`Engine::dflash_release`] on every rank.
    pub fn dflash_release(&mut self, slot: usize) {
        if let Some(seen) = self.passes.seen.get_mut(slot) {
            *seen = 0;
        }
        for rank in &mut self.ranks {
            rank.dflash_release(slot);
        }
    }

    /// [`Engine::dflash_let_go`] on every rank (ABI 86's `let_go_drafting`), so the ranks stand alike: none holds the
    /// seat's ring or context.
    pub fn dflash_let_go(&mut self, slot: usize) {
        if let Some(seen) = self.passes.seen.get_mut(slot) {
            *seen = 0;
        }
        for rank in &mut self.ranks {
            rank.dflash_let_go(slot);
        }
    }

    /// [`Engine::dflash_take_in`] on every rank (the seat's next request starts).
    pub fn dflash_take_in(&mut self, slot: usize) {
        for rank in &mut self.ranks {
            rank.dflash_take_in(slot);
        }
    }

    /// **One draft of up to `want` proposals for `slot` after `anchor`**: every rank runs its share of the drafter's
    /// pass at once (the output and down products added over the ranks by the group's exchange, so every rank holds the
    /// same proposal rows), applies its block of the target's head to them and answers the sixteen largest of each row
    /// (indices from its block's first row); the offers merge in the one-card pick's order and rank 0 walks the
    /// selector's paths over them. No proposals where the drafter's pool has no ring.
    ///
    /// **The ranks must stand alike before any of them launches**, since a share that launched waits in the exchange
    /// for every other: where the ranks hold the seat's context or ring apart, every rank forgets the seat's context
    /// (it drafts by prompt lookup until its next sequence), never a fence. A rank that fails once every rank stood
    /// alike fences the group (its exchange is no longer the others').
    ///
    /// # Errors
    /// A fenced group, a seat the drafter does not know, or a rank's refusal.
    pub fn dflash_draft_one(&mut self, slot: u32, anchor: u32, want: usize) -> R<Vec<u32>> {
        self.live()?;
        let seat = slot as usize;
        let first = self
            .ranks
            .first()
            .ok_or("a group of no rank")?
            .dflash_seat_mark(seat);
        if self
            .ranks
            .iter()
            .any(|rank| rank.dflash_seat_mark(seat) != first)
        {
            for rank in &mut self.ranks {
                rank.dflash_forget(seat);
            }
            return Ok(Vec::new());
        }
        let bases = self.pick_bases();
        let drafts: Vec<R<Option<crate::engine::RawDraft>>> = std::thread::scope(|scope| {
            let runs: Vec<_> = self
                .ranks
                .iter_mut()
                .map(|rank| scope.spawn(move || rank.dflash_draft_raw(slot, anchor, want)))
                .collect();
            runs.into_iter()
                .map(|run| {
                    run.join()
                        .map_err(|_| EngineError("a rank's drafter share panicked".into()))?
                })
                .collect()
        });
        // the same refusal on every rank is the seat's (it came before any launch); anything else is a rank's
        if let Some(Err(error)) = drafts.first()
            && drafts
                .iter()
                .all(|draft| draft.as_ref().err().is_some_and(|other| other.0 == error.0))
        {
            let error = EngineError(error.0.clone());
            for rank in &mut self.ranks {
                rank.dflash_forget(seat);
            }
            return Err(error);
        }
        let mut raws = Vec::with_capacity(drafts.len());
        for (rank, draft) in drafts.into_iter().enumerate() {
            match draft {
                Ok(raw) => raws.push(raw),
                Err(error) => {
                    return Err(EngineError(
                        self.fence
                            .set(&format!("rank {rank}'s drafter share failed: {error}")),
                    ));
                }
            }
        }
        if raws.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        let Some(raws) = raws.into_iter().collect::<Option<Vec<_>>>() else {
            return Err(EngineError(self.fence.set(
                "the ranks' drafter shares held the seat's ring apart in a draft",
            )));
        };
        let rows = raws[0].rows();
        let mut offers: Vec<Vec<(u32, f32)>> = vec![Vec::new(); rows];
        for (raw, base) in raws.iter().zip(&bases) {
            let (indices, values) = raw.candidates();
            if raw.rows() != rows {
                return Err(EngineError(self.fence.set(
                    "the ranks' drafter shares answered drafts of different rows",
                )));
            }
            for (row, offer) in offers.iter_mut().enumerate() {
                let at = row * crate::emitter::kernels::top_candidates::CANDIDATES;
                for k in 0..crate::emitter::kernels::top_candidates::CANDIDATES {
                    offer.push((base + indices[at + k], values[at + k]));
                }
            }
        }
        let merged: Vec<(u32, f32)> = offers
            .iter()
            .flat_map(|offer| crate::engine::merge_candidates(offer))
            .collect();
        self.ranks[0].dflash_walk(&raws[0], &merged)
    }
}

/// **Measures every link of the group**, pair `(a, b)` for `a < b` in that order, as the links run while the
/// group computes:
///
/// - *Woken first.* An idle card sits in its lowest performance state with its PCIe link trained down to
///   generation 1, and peer copies alone do not raise it (3.4 GB/s for seconds of 32 MiB copies on a 3090 pair
///   that moves 26.2 GB/s once its cards run a kernel). Every card of the group first runs a
///   [`LINK_WAKE_NS`] spin kernel, all at once.
/// - *Latency*: a 4-byte peer copy ([`LINK_LATENCY_TIMES`] timed after [`LINK_WARM_UPS`] untimed, the median).
/// - *Rate*: a [`LINK_PROBE_BYTES`] (32 MiB) peer copy ([`LINK_BULK_TIMES`] timed after [`LINK_WARM_UPS`]
///   untimed, the median).
///
/// Each copy (`cuMemcpyPeer`) is timed from its queueing to both cards' synchronize, in each direction; a link's
/// figures are its slower direction's (the exchange moves data both ways). Four cards take about 0.2 s, the wake
/// kernel's module load included.
///
/// # Errors
/// A driver refusal.
pub(crate) fn measure_links(cards: &[Arc<Card>]) -> R<Vec<MeasuredPeerLink>> {
    wake(cards)?;
    let buffers = cards
        .iter()
        .map(|card| card.alloc(LINK_PROBE_BYTES))
        .collect::<Result<Vec<_>, _>>()
        .map_err(fail)?;
    let median = |from: usize, to: usize, bytes: usize, times: usize| -> R<std::time::Duration> {
        let mut timed = Vec::with_capacity(times);
        for round in 0..LINK_WARM_UPS + times {
            let start = std::time::Instant::now();
            buffers[to].copy_from(&buffers[from], bytes).map_err(fail)?;
            cards[to].synchronize().map_err(fail)?;
            cards[from].synchronize().map_err(fail)?;
            if round >= LINK_WARM_UPS {
                timed.push(start.elapsed());
            }
        }
        timed.sort_unstable();
        Ok(timed[timed.len() / 2])
    };
    let nanos = |d: std::time::Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX).max(1);
    let mut links = Vec::new();
    for a in 0..cards.len() {
        for b in a + 1..cards.len() {
            let hop =
                median(a, b, 4, LINK_LATENCY_TIMES)?.max(median(b, a, 4, LINK_LATENCY_TIMES)?);
            let bulk = median(a, b, LINK_PROBE_BYTES, LINK_BULK_TIMES)?.max(median(
                b,
                a,
                LINK_PROBE_BYTES,
                LINK_BULK_TIMES,
            )?);
            links.push(MeasuredPeerLink {
                rank_a: a,
                rank_b: b,
                latency_ns: nanos(hop),
                bytes_per_second: (LINK_PROBE_BYTES as u128 * 1_000_000_000
                    / u128::from(nanos(bulk)))
                .try_into()
                .unwrap_or(u64::MAX)
                .max(1),
            });
        }
    }
    Ok(links)
}

/// Runs a [`LINK_WAKE_NS`] spin kernel on every card at once and waits for them: what raises an idle card's
/// performance state and PCIe link speed before its links are timed.
///
/// # Errors
/// A driver refusal.
fn wake(cards: &[Arc<Card>]) -> R<()> {
    const WAKE: &str = ".version 7.8\n.target sm_86\n.address_size 64\n\n.visible .entry wake(.param .u64 ns)\n{\n    \
        .reg .pred %p;\n    .reg .b64 %t<3>;\n    ld.param.u64 %t1, [ns];\n    mov.u64 %t0, %globaltimer;\n    \
        add.u64 %t1, %t0, %t1;\nspin:\n    mov.u64 %t2, %globaltimer;\n    setp.lt.u64 %p, %t2, %t1;\n    \
        @%p bra spin;\n    ret;\n}\n";
    let modules = cards
        .iter()
        .map(|card| card.load_ptx(WAKE))
        .collect::<Result<Vec<_>, _>>()
        .map_err(fail)?;
    for module in &modules {
        module
            .function("wake")
            .map_err(fail)?
            .launch([1, 1, 1], [32, 1, 1], 0, &[Arg::U64(LINK_WAKE_NS)], None)
            .map_err(fail)?;
    }
    cards
        .iter()
        .try_for_each(|card| card.synchronize())
        .map_err(fail)
}

/// Bytes of the peer copy that measures a link's rate.
const LINK_PROBE_BYTES: usize = 32 << 20;
/// Untimed copies before a figure's timed ones.
const LINK_WARM_UPS: usize = 2;
/// Timed 4-byte copies a link's latency is the median of.
const LINK_LATENCY_TIMES: usize = 9;
/// Timed bulk copies a link's rate is the median of.
const LINK_BULK_TIMES: usize = 5;
/// How long the kernel that wakes every card before the links are timed spins.
const LINK_WAKE_NS: u64 = 20_000_000;

/// One measured link of a group: ranks `rank_a < rank_b`, a four-byte peer copy's median time and a 32 MiB copy's
/// median rate, each its slower direction's, on woken cards (see [`measure_links`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeasuredPeerLink {
    pub(crate) rank_a: usize,
    pub(crate) rank_b: usize,
    pub(crate) latency_ns: u64,
    pub(crate) bytes_per_second: u64,
}

/// **Every rank's engine shape of a group of `ranks`**, from the whole model's shape alone (the plan the load cuts).
///
/// # Errors
/// What the plan refuses: a group the model does not divide into whole canonical pieces.
pub(crate) fn rank_shapes(shape: &EngineShape, ranks: usize) -> R<Vec<EngineShape>> {
    Ok(shard::plans(shape, ranks)?
        .iter()
        .map(|plan| plan.shape(shape))
        .collect())
}

/// **Every rank's weight bytes of a group of `ranks`** by the shared residency rule
/// (`tenta_tensor_parallel::residency::OwnHeadsShape::rank_weight_bytes`), the figure a load of every layer reads.
///
/// # Errors
/// What the plan or the rule refuses.
pub(crate) fn rank_weight_bytes(shape: &EngineShape, ranks: usize) -> R<Vec<u64>> {
    let model = shard::own_heads_shape(shape);
    shard::plans(shape, ranks)?
        .iter()
        .map(|plan| {
            model
                .rank_weight_bytes(&plan.share)
                .map(|bytes| bytes.total())
                .map_err(fail)
        })
        .collect()
}

/// **The BF16 embedding each rank of a hybrid group keeps in host memory** where the host asked for it
/// ([`crate::engine::host_embedding_requested`]): every rank reads the whole table, so each keeps its own (the 27B's
/// 2,542,796,800 B a rank); zero where it was not asked or for a dense shape.
pub(crate) fn host_kept_embedding(shape: &EngineShape) -> u64 {
    if crate::engine::host_embedding_requested() {
        crate::engine::host_embedding_offer(
            u64::from(shape.vocabulary),
            u64::from(shape.hidden),
            !shape.is_dense(),
        )
    } else {
        0
    }
}

/// **The weight bytes each rank of a group of `ranks` holds on its card**: [`rank_weight_bytes`] less the embedding it
/// keeps in host memory ([`host_kept_embedding`]), the figure its placement answers and its ledger holds (the load reads
/// [`rank_weight_bytes`] of its source either way).
///
/// # Errors
/// As [`rank_weight_bytes`].
pub(crate) fn rank_weights_on_card(shape: &EngineShape, ranks: usize) -> R<Vec<u64>> {
    let kept = host_kept_embedding(shape);
    Ok(rank_weight_bytes(shape, ranks)?
        .into_iter()
        .map(|bytes| bytes.saturating_sub(kept))
        .collect())
}

/// The device bytes one rank holds for the exchange of a group of `ranks` stepping at `limits`: its areas, and what the
/// rank's decode graphs hold past one card's (a rank's graph budget of the exchange's further nodes, against one
/// card's: `EngineShape::recorded_graph_bytes`; the rest is in the rank's working set).
pub(crate) fn exchange_bytes(shape: &EngineShape, limits: &EngineLimits, ranks: usize) -> u64 {
    let graphs = shape
        .recorded_graph_bytes(ranks, limits)
        .saturating_sub(shape.graph_bytes());
    exchange::rank_bytes(exchange_capacity(shape, limits), ranks) + graphs
}

/// Whether an all-reduce of `elements` f32 in a group past a pair runs two-shot (else one-shot), by the pairwise
/// exchange's rule; the pull exchange runs two-shot from fewer elements, which
/// answers the same for the pass classes the composition names (one row, 32 and 256).
pub(crate) const fn two_shot(elements: u64) -> bool {
    elements >= exchange::PUSH_TWO_SHOT_FROM as u64 && elements.is_multiple_of(4)
}

#[cfg(test)]
mod tests {
    /// The ids' block tables the working-set word prices in `host_held_bytes` beside a streamed cut's store: `seats` ids of
    /// the window's `max_blocks` blocks and its padding block, four bytes a block id.
    use super::*;
    use crate::driver::{DeviceBuffer, Driver};
    use std::time::{Duration, Instant};

    /// **The picks of a split vocabulary join to the pick of the whole row**: over rows with ties across the cuts,
    /// signed zeros, `NaN`, negative infinity and rows with no number, split in uneven parts (an empty-handed rank
    /// among them), each part's pick by the per-part rule (`greedy_pick_reference`) and joined in rank order, the
    /// record equals `GreedyPickRepr::of_row` of the whole row. The rule that must hold for a rank group.
    #[test]
    fn picks_joined_in_rank_order_are_the_whole_rows_pick() {
        use crate::emitter::kernels::greedy_pick::greedy_pick_reference;
        use tenta_device::plugin::repr::GreedyPickRepr;
        let mut state = 0x1234_5678_9abc_def1_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..400 {
            let width = 8 + (next() % 40) as usize;
            let mut row: Vec<f32> = (0..width)
                .map(|_| match next() % 9 {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    2 => -0.0,
                    3 => 0.0,
                    4 => 3.0,
                    _ => (next() % 5) as f32 - 2.0,
                })
                .collect();
            if case % 7 == 0 {
                row.fill(f32::NAN);
            }
            if case % 11 == 0 {
                row.iter_mut()
                    .for_each(|v| *v = if v.is_nan() { *v } else { f32::NEG_INFINITY });
            }
            let ranks = 2 + (next() % 3) as usize;
            let mut cuts: Vec<usize> = (1..ranks)
                .map(|_| (next() as usize) % (width + 1))
                .collect();
            cuts.sort_unstable();
            let edges: Vec<usize> = std::iter::once(0)
                .chain(cuts)
                .chain(std::iter::once(width))
                .collect();
            let parts: Vec<Vec<[u32; 4]>> = edges
                .windows(2)
                .map(|w| {
                    let (token, count, bits) = greedy_pick_reference(&row[w[0]..w[1]]);
                    vec![[token, count, bits, 0]]
                })
                .collect();
            let bases: Vec<u32> = edges[..edges.len() - 1].iter().map(|e| *e as u32).collect();
            let joined = crate::emitter::kernels::greedy_pick::join_picks(&parts, &bases, 1)[0];
            let whole = GreedyPickRepr::of_row(&row);
            assert_eq!(
                joined,
                [whole.token, whole.candidates, whole.value, 0],
                "row {row:?} cut at {edges:?}"
            );
        }
    }

    /// The cards of the card tests where `TENTA_NVIDIA_TP_CARDS` names none (CUDA ordinals, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
    const DEFAULT_TEST_CARDS: [u32; 4] = [1, 3, 4, 5];

    /// [`DEFAULT_TEST_CARDS`] or `TENTA_NVIDIA_TP_CARDS`, or `None` with the test named as SKIPPED where fewer than
    /// `least` are this machine's ([`crate::plugin::test_cards_or_skip`]).
    pub(super) fn cards_or_skip(least: usize) -> Option<Vec<u32>> {
        crate::plugin::test_cards_or_skip(&DEFAULT_TEST_CARDS, least)
    }

    /// The hybrid model the card tests load: the bench's Qwen 3.8 27B MXFP4 in the test-models directory.
    fn test_model() -> std::path::PathBuf {
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into()
    }

    const LAYERS: usize = 8;
    const LIMITS: EngineLimits = EngineLimits {
        seats: 1,
        pool_blocks: 4,
        max_blocks: 4,
        max_rows: 1,
        verify_lanes: 1,
        state_pages: 0,
        attention_accumulate: None,
    };

    /// A group of the model's first [`LAYERS`] layers over `cards`, its waits bounded by `budget` and, with
    /// `fault`, that rank running no exchange from that epoch on; seat 0's table row written.
    fn group(
        cards: &[Arc<Card>],
        budget: Duration,
        fault: Option<(usize, u32)>,
    ) -> TensorGroup<Engine> {
        let path = test_model();
        let shape = Engine::shape_of(&GgufFile::open(&path).expect("model")).expect("shape");
        let exchanges = exchange::flag_group_with(
            cards,
            exchange_capacity(&shape, &LIMITS),
            u64::try_from(budget.as_nanos()).unwrap(),
            fault,
            exchange::variant(cards.len()),
            exchange::ExchangeWire::F32,
        )
        .expect("exchanges");
        let mut group =
            TensorGroup::<Engine>::load_over(cards, &path, shape, LIMITS, Some(LAYERS), exchanges)
                .expect("group");
        group.set_table_row(0, &[0, 1, 2, 3]).expect("table row");
        group
    }

    fn row(position: u32) -> [StepRow; 1] {
        [StepRow {
            slot: 0,
            token: 760 + position,
            position,
        }]
    }

    /// **A rank that stops mid-step fences the group, never hangs it**: rank `faulty` runs no exchange from the
    /// fourth step's sixth all-reduce on (each step of [`LAYERS`] layers is `2 * LAYERS` of them). That step ends
    /// within the budget on every rank with the group fenced and the refusal naming the faulty rank and every rank's
    /// card; every later call refuses at once with the same words; dropping the group returns; a new group on the same
    /// cards steps and answers the logits of a group that never failed.
    fn fenced(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let faulty = cards.len() / 2;
        let budget = Duration::from_millis(300);
        let epoch = u32::try_from(3 * 2 * LAYERS + 6).unwrap();
        let mut broken = group(&cards, budget, Some((faulty, epoch)));
        for position in 0..3 {
            broken
                .step(&row(position), 1)
                .expect("the steps before the fault");
        }
        let before = broken.logits(0).expect("logits");
        let started = Instant::now();
        let refused = broken.step(&row(3), 1).expect_err("the step of the fault");
        let took = started.elapsed();
        eprintln!(
            "cards {ordinals:?}: the faulty step returned after {:.1} ms (budget {budget:?}): {}",
            took.as_secs_f64() * 1e3,
            refused.0
        );
        assert!(
            took >= budget && took < budget + Duration::from_secs(1),
            "{took:?}"
        );
        assert!(
            refused.0.starts_with("tensor group fenced: "),
            "{}",
            refused.0
        );
        assert!(
            refused
                .0
                .contains(&format!("waiting for rank {faulty} at its ready word")),
            "{}",
            refused.0
        );
        for (rank, card) in cards.iter().enumerate() {
            assert!(
                refused
                    .0
                    .contains(&format!("rank {rank} on {}", card_name(card))),
                "the fence names every rank's card: {}",
                refused.0
            );
        }
        assert_eq!(broken.fenced().as_deref(), Some(refused.0.as_str()));
        let started = Instant::now();
        assert_eq!(broken.step(&row(4), 1), Err(refused.clone()));
        assert_eq!(broken.logits(0), Err(refused.clone()));
        assert_eq!(broken.reset_slot(0), Err(refused.clone()));
        assert_eq!(broken.set_table_row(0, &[0, 1, 2, 3]), Err(refused.clone()));
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "a fenced group's refusals wait"
        );
        let started = Instant::now();
        drop(broken);
        eprintln!(
            "cards {ordinals:?}: the fenced group dropped in {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        // the cards still work: a new group steps as the broken one did before its fault
        let mut whole = group(&cards, budget, None);
        for position in 0..3 {
            whole.step(&row(position), 1).expect("a new group steps");
        }
        assert!(
            whole.logits(0).expect("logits") == before,
            "the new group answers other logits"
        );
        whole
            .step(&row(3), 1)
            .expect("and past the step that failed");
        assert!(whole.fenced().is_none());
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_rank_that_stops_fences_the_group_and_the_cards_keep_working() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        fenced(&cards);
        fenced(&cards[..2]);
    }

    /// The prompts of the halved-pass card tests: six seats of 1,500 down to 40 tokens, two decode tokens past each.
    const HALVED_LENGTHS: [usize; 6] = [1500, 1200, 700, 300, 130, 40];
    const HALVED_DECODES: usize = 2;

    /// Six seats of up to 1,600 positions and passes of [`crate::engine::halved_pass::HALVED_PASS_ROWS`] rows.
    const HALVED_LIMITS: EngineLimits = EngineLimits {
        seats: HALVED_LENGTHS.len(),
        pool_blocks: HALVED_LENGTHS.len() * 100,
        max_blocks: 100,
        max_rows: crate::engine::halved_pass::HALVED_PASS_ROWS as usize,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };

    /// Seat `seat`'s prompt and decode tokens.
    fn halved_tokens(seat: usize) -> Vec<u32> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (seat as u64 + 1);
        (0..HALVED_LENGTHS[seat] + HALVED_DECODES)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                1 + (state % 200_000) as u32
            })
            .collect()
    }

    /// FNV-1a over `bytes`.
    fn fold(bytes: impl IntoIterator<Item = u8>) -> u64 {
        bytes
            .into_iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            })
    }

    /// One labelled hash: a row's logits, or a seat's recurrent state.
    type Answer = (String, u64);

    /// The logits of head row `row` of `group`'s last call, folded; every value a number.
    fn head_hash(group: &TensorGroup<Engine>, row: usize) -> u64 {
        let row = group.logits(row).expect("logits");
        assert!(
            row.iter().all(|value| value.is_finite()),
            "a row with no number"
        );
        fold(row.iter().flat_map(|value| value.to_bits().to_le_bytes()))
    }

    /// **The rows a call of `rows` rows reads its head for**: each run's last row (`ends`), the call's first two rows, the
    /// rows either side of the halves' cut and interior rows every 61 rows, ascending and within a pass's logit rows.
    fn spread_heads(rows: usize, ends: &[usize]) -> Vec<u32> {
        let half = crate::engine::halved_pass::HALVED_PASS_ROWS as usize / 2;
        let mut heads: Vec<usize> = (0..rows)
            .step_by(61)
            .chain([1, half - 1, half, half + 1, rows - 1])
            .chain(ends.iter().copied())
            .filter(|&row| row < rows)
            .collect();
        heads.sort_unstable();
        heads.dedup();
        assert!(heads.len() <= crate::engine::PASS_LOGIT_ROWS);
        heads.into_iter().map(|row| row as u32).collect()
    }

    /// Seats `0..seats` emptied, each on its own blocks.
    fn empty_seats(group: &mut TensorGroup<Engine>, seats: usize) {
        for slot in 0..seats {
            let table: Vec<u32> = (0..HALVED_LIMITS.max_blocks)
                .map(|b| (slot * HALVED_LIMITS.max_blocks + b) as u32)
                .collect();
            group.set_table_row(slot, &table).expect("table row");
            group.reset_slot(slot).expect("empty seat");
        }
    }

    /// Runs `runs` as one call with [`spread_heads`] and answers every head row, labelled by `name` and the row.
    fn call_rows(
        group: &mut TensorGroup<Engine>,
        name: &str,
        runs: &[crate::engine::MixedRun<'_>],
    ) -> Vec<Answer> {
        let mut end = 0;
        let ends: Vec<usize> = runs
            .iter()
            .map(|run| {
                end += run.tokens.len();
                end - 1
            })
            .collect();
        let heads = spread_heads(end, &ends);
        group.step_runs(runs, &heads).expect("a call");
        heads
            .iter()
            .enumerate()
            .map(|(k, &row)| (format!("{name} row {row}"), head_hash(group, k)))
            .collect()
    }

    /// **The six prompts on `group` from empty seats**, in calls of one `chunk`-row chunk, or (`pack`) of the next chunk
    /// of every seat up to 1,024 rows, then two decode steps of every seat. Answers first each seat's last prompt row, its
    /// two decode rows and its whole recurrent state (which no call layout may move), then every call's head rows
    /// ([`spread_heads`]: interior rows and the rows either side of the halves' cut among them) in call order.
    fn halved_answers(
        group: &mut TensorGroup<Engine>,
        chunk: usize,
        pack: bool,
    ) -> (Vec<Answer>, Vec<Answer>) {
        let seats = HALVED_LENGTHS.len();
        let prompts: Vec<Vec<u32>> = (0..seats).map(halved_tokens).collect();
        empty_seats(group, seats);
        let mut queue: Vec<(usize, usize, usize)> = Vec::new();
        if pack {
            for index in 0..HALVED_LENGTHS[0].div_ceil(chunk) {
                for (slot, &length) in HALVED_LENGTHS.iter().enumerate() {
                    let first = index * chunk;
                    if first < length {
                        queue.push((slot, first, chunk.min(length - first)));
                    }
                }
            }
        } else {
            for (slot, &length) in HALVED_LENGTHS.iter().enumerate() {
                for first in (0..length).step_by(chunk) {
                    queue.push((slot, first, chunk.min(length - first)));
                }
            }
        }
        let mut last = vec![0_u64; seats];
        let mut calls = Vec::new();
        let mut at = 0;
        while at < queue.len() {
            let mut call: Vec<(usize, usize, usize)> = Vec::new();
            let mut rows = 0;
            while let Some(&item) = queue.get(at) {
                if rows + item.2 > HALVED_LIMITS.max_rows
                    || call.iter().any(|taken| taken.0 == item.0)
                    || !call.is_empty() && !pack
                {
                    break;
                }
                rows += item.2;
                call.push(item);
                at += 1;
            }
            let runs: Vec<crate::engine::MixedRun<'_>> = call
                .iter()
                .map(|&(slot, first, width)| crate::engine::MixedRun {
                    slot: slot as u32,
                    first: first as u32,
                    tokens: &prompts[slot][first..first + width],
                    decode: false,
                })
                .collect();
            let rows = call_rows(group, &format!("{chunk}-row call {}", calls.len()), &runs);
            // each run's last row is a head row: its row of the call is the run's end
            let mut end = 0;
            for &(slot, first, width) in &call {
                end += width;
                if first + width == HALVED_LENGTHS[slot] {
                    let label = format!(" row {}", end - 1);
                    last[slot] = rows
                        .iter()
                        .find(|(name, _)| name.ends_with(&label))
                        .expect("a run's last row is read")
                        .1;
                }
            }
            calls.push(rows);
        }
        let mut seat_answers = Vec::new();
        let mut decoded = vec![Vec::new(); seats];
        for step in 0..HALVED_DECODES {
            let tokens: Vec<[u32; 1]> = (0..seats)
                .map(|slot| [prompts[slot][HALVED_LENGTHS[slot] + step]])
                .collect();
            let runs: Vec<crate::engine::MixedRun<'_>> = (0..seats)
                .map(|slot| crate::engine::MixedRun {
                    slot: slot as u32,
                    first: (HALVED_LENGTHS[slot] + step) as u32,
                    tokens: &tokens[slot],
                    decode: true,
                })
                .collect();
            let heads: Vec<u32> = (0..seats as u32).collect();
            group.step_runs(&runs, &heads).expect("a decode call");
            for (slot, rows) in decoded.iter_mut().enumerate() {
                rows.push(head_hash(group, slot));
            }
        }
        for slot in 0..seats {
            seat_answers.push((format!("seat {slot} last prompt row"), last[slot]));
            for (step, &hash) in decoded[slot].iter().enumerate() {
                seat_answers.push((format!("seat {slot} decode {step}"), hash));
            }
            let state = fold(group.snapshot_slot(slot).expect("the seat's state"));
            seat_answers.push((format!("seat {slot} state"), state));
        }
        (seat_answers, calls.concat())
    }

    /// **Odd, narrower and mixed passes beside the halved ones**, from empty seats 0 to 2: seat 0's first 1,024 rows (a
    /// halved pass), its next 476 (a narrower pass), its first decode row beside seat 1's first 1,023 prompt rows (a mixed
    /// pass of 1,024 rows), then seat 2's first 177 (an odd pass: a recurrent seat's prompt run starts on a multiple of
    /// 16, so seat 1 is not continued at 1,023); every call's head rows and the three seats' states.
    fn mixed_answers(group: &mut TensorGroup<Engine>) -> Vec<Answer> {
        let prompts: Vec<Vec<u32>> = (0..3).map(halved_tokens).collect();
        empty_seats(group, 3);
        let run = |slot: usize, first: usize, width: usize, decode: bool| crate::engine::MixedRun {
            slot: slot as u32,
            first: first as u32,
            tokens: &prompts[slot][first..first + width],
            decode,
        };
        let mut answers = call_rows(group, "halved", &[run(0, 0, 1024, false)]);
        answers.extend(call_rows(group, "narrower", &[run(0, 1024, 476, false)]));
        answers.extend(call_rows(
            group,
            "mixed",
            &[run(0, 1500, 1, true), run(1, 0, 1023, false)],
        ));
        answers.extend(call_rows(group, "odd", &[run(2, 0, 177, false)]));
        for slot in 0..3 {
            let state = fold(group.snapshot_slot(slot).expect("the seat's state"));
            answers.push((format!("seat {slot} state after the mixed calls"), state));
        }
        answers
    }

    /// Every answer of `halves` equals the same-labelled answer of `wide`, named where one differs.
    fn same_answers(halves: &[Answer], wide: &[Answer], what: &str) {
        assert_eq!(halves.len(), wide.len(), "{what}: the answers' count");
        for ((label, a), (other, b)) in halves.iter().zip(wide) {
            assert_eq!(label, other, "{what}: the answers' order");
            assert_eq!(a, b, "{what}: {label}");
        }
    }

    /// **A group of four answers its passes in halves with the wide passes' bytes.** On four cards (the rule's group of
    /// sm_86), the six prompts of [`HALVED_LENGTHS`] (eight layers of the 27B MXFP4) run in calls of 1,024 rows (seat 0's
    /// and seat 1's first 1,024 rows: one seat whose rows lie in both halves) and then packed in chunks of 256 (four seats
    /// in one pass of 1,024 rows), then [`mixed_answers`]'s halved, narrower, mixed (one decode row beside 1,023 prompt
    /// rows) and odd passes, once on a group whose ranks run those passes in halves and once on a group whose halves were
    /// taken away. Row by row, every call's head rows (interior rows and the rows either side of the halves' cut among
    /// them, [`spread_heads`]), every seat's last prompt row, its two decode rows and its whole recurrent state are the
    /// same bytes; on each group the two call layouts answer each seat alike; and every rank of the first group ran those
    /// five passes of 1,024 rows in halves.
    ///
    /// **Mutation.** Drop the side's wait for a half's products (`hand_to_side`), or the pass's wait for a half's exchange
    /// before its input products or before its feed-forward products (`wait_side`): the bytes differ. (The wait at the
    /// pass's end has no mutation that shows: the head's row gather runs on the card's legacy stream, which waits for
    /// every blocking stream, the side among them.)
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_group_of_four_answers_its_passes_in_halves_with_the_wide_bytes() {
        halves_answer_the_wide_bytes(4);
    }

    /// **A pair answers its passes in halves with the wide passes' bytes**: [`halves_answer_the_wide_bytes`] on two
    /// cards, the rule's pair of sm_86, whose side stream is the urgent one.
    #[test]
    #[ignore = "opens cards 1 and 3 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_pair_answers_its_passes_in_halves_with_the_wide_bytes() {
        halves_answer_the_wide_bytes(2);
    }

    /// The halves against the wide passes on the first `ranks` test cards (the group of four's doc).
    fn halves_answer_the_wide_bytes(ranks: usize) {
        let Some(cards) = cards_or_skip(ranks) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = cards[..ranks]
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        if crate::engine::target_of(&opened[0]).expect("a target") != crate::kernel::Target::Sm86 {
            eprintln!("SKIPPED: the halves' rule is on for sm_86 only");
            return;
        }
        let path = test_model();
        let mut answers: Vec<Vec<Answer>> = Vec::new();
        for wide in [false, true] {
            let mut group =
                TensorGroup::<Engine>::load(&opened, &path, HALVED_LIMITS, Some(LAYERS))
                    .expect("group");
            if wide {
                for rank in &mut group.ranks {
                    rank.take_halves_away();
                }
            }
            let (whole_seats, whole_calls) = halved_answers(&mut group, 1024, false);
            let (packed_seats, packed_calls) = halved_answers(&mut group, 256, true);
            same_answers(
                &whole_seats,
                &packed_seats,
                "calls of 1,024 rows against packed chunks of 256",
            );
            let mixed = mixed_answers(&mut group);
            for (index, rank) in group.ranks.iter().enumerate() {
                let passes = rank.halved_passes();
                if wide {
                    assert_eq!(passes, None, "rank {index}");
                } else {
                    // seats 0's and 1's first calls, the packed call of seats 0 to 3, the mixed answers' halved and
                    // mixed calls
                    assert_eq!(passes, Some(5), "rank {index}");
                }
            }
            answers.push([whole_seats, whole_calls, packed_seats, packed_calls, mixed].concat());
        }
        same_answers(
            &answers[0],
            &answers[1],
            "the halves against the wide passes",
        );
    }

    /// **A rank that stops between a pass's two halves' exchanges fences the group by name, and nothing hangs.** On four
    /// cards, rank 2 runs no exchange from the first layer's second half's reduce-scatter on (epoch 3: each exchange
    /// kernel takes the next epoch from 1, and the first half's reduce-scatter and gather ran at 1 and 2): the first pass
    /// of 1,024 rows returns within the budget with the group fenced and the refusal naming the rank that waited for rank
    /// 2 at that epoch; every later call refuses at once; the group drops.
    ///
    /// **Mutation.** Make the side a non-blocking stream, drop the pass's waits for it and settle a step on the pass's
    /// stream instead of the card: the call returns a pass before the side's stopped exchange is seen.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_rank_stopped_between_the_halves_fences_the_group_by_name() {
        let Some(cards) = cards_or_skip(4) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = cards[..4]
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        if crate::engine::target_of(&opened[0]).expect("a target") != crate::kernel::Target::Sm86 {
            eprintln!("SKIPPED: the halves' rule is on for sm_86 only");
            return;
        }
        let (faulty, epoch) = (2, 3);
        let budget = Duration::from_millis(300);
        let path = test_model();
        let shape = Engine::shape_of(&GgufFile::open(&path).expect("model")).expect("shape");
        let exchanges = exchange::flag_group_with(
            &opened,
            exchange_capacity(&shape, &HALVED_LIMITS),
            u64::try_from(budget.as_nanos()).unwrap(),
            Some((faulty, epoch)),
            exchange::variant(opened.len()),
            exchange::ExchangeWire::F32,
        )
        .expect("exchanges");
        let mut group = TensorGroup::<Engine>::load_over(
            &opened,
            &path,
            shape,
            HALVED_LIMITS,
            Some(LAYERS),
            exchanges,
        )
        .expect("group");
        let table: Vec<u32> = (0..HALVED_LIMITS.max_blocks as u32).collect();
        group.set_table_row(0, &table).expect("table row");
        group.reset_slot(0).expect("empty seat");
        let prompt = halved_tokens(0);
        let rows = crate::engine::halved_pass::HALVED_PASS_ROWS as usize;
        let run = [crate::engine::MixedRun {
            slot: 0,
            first: 0,
            tokens: &prompt[..rows],
            decode: false,
        }];
        let started = Instant::now();
        let refused = group
            .step_runs(&run, &[rows as u32 - 1])
            .expect_err("the pass of the fault");
        let took = started.elapsed();
        eprintln!(
            "cards {cards:?}: the faulty pass returned after {:.1} ms (budget {budget:?}): {}",
            took.as_secs_f64() * 1e3,
            refused.0
        );
        assert!(
            group
                .ranks
                .iter()
                .all(|rank| rank.halved_passes() == Some(1)),
            "the pass ran in halves"
        );
        assert!(
            took >= budget && took < budget + Duration::from_secs(1),
            "{took:?}"
        );
        assert!(
            refused.0.starts_with("tensor group fenced: "),
            "{}",
            refused.0
        );
        assert!(
            refused
                .0
                .contains(&format!("waiting for rank {faulty} at its "))
                && refused.0.contains(&format!("of all-reduce epoch {epoch},")),
            "{}",
            refused.0
        );
        assert_eq!(group.fenced().as_deref(), Some(refused.0.as_str()));
        let started = Instant::now();
        assert_eq!(
            group.step_runs(&run, &[rows as u32 - 1]),
            Err(refused.clone())
        );
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "a fenced group's refusal waits"
        );
        let started = Instant::now();
        drop(group);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// **A group's asynchronous snapshot page is its synchronous page, byte for byte**: at several cuts of seat 0's
    /// prompt, the page every rank queued into its part of one pinned page, with further rows stepped behind the copy
    /// before it is waited for, equals the synchronous page read at the cut; the seat restored from it answers the
    /// next row's logits bit for bit as the seat stepped there cold. Then **a copy that runs out of its budget fences
    /// the group by name**: the copy is waited for with a zero budget the moment it is queued, the refusal names
    /// rank 0's copy, and every later call refuses with the same words.
    fn async_snapshot(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let mut group = group(&cards, Duration::from_secs(5), None);
        let pinned = group.pinned_page().expect("pinned page");
        assert_eq!(pinned.len() as u64, group.snapshot_page_bytes());
        for (cut, then) in [(1u32, 2u32), (5, 7), (17, 20), (40, 23)] {
            group.reset_slot(0).expect("reset");
            for position in 0..cut {
                group.step(&row(position), 1).expect("prompt");
            }
            let sync = group.snapshot_slot(0).expect("synchronous page");
            let copy = group.snapshot_slot_async(0, &pinned).expect("queued");
            for position in cut..cut + then {
                group.step(&row(position), 1).expect("rows behind the copy");
            }
            copy.wait().expect("the copy completes");
            assert_eq!(sync.len(), pinned.len());
            let differing = sync
                .iter()
                .zip(pinned.as_slice())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 0, "cut {cut}: {differing} bytes differ");
            // the cold logits at the cut, then the seat moves on, is restored and steps the same row again
            group.reset_slot(0).expect("reset");
            for position in 0..=cut {
                group.step(&row(position), 1).expect("cold");
            }
            let cold = group.logits(0).expect("logits");
            for position in cut + 1..cut + then {
                group.step(&row(position), 1).expect("past the cut");
            }
            group.restore_slot(0, pinned.as_slice()).expect("restore");
            group.step(&row(cut), 1).expect("hit");
            let hit = group.logits(0).expect("logits");
            assert!(
                cold.iter()
                    .zip(&hit)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "cut {cut}: the restored seat answers other logits"
            );
            eprintln!(
                "cards {ordinals:?}, cut {cut}: page of {} bytes equal, hit == cold",
                sync.len()
            );
        }
        let mut copy = group.snapshot_slot_async(0, &pinned).expect("queued");
        copy.budget = Duration::ZERO;
        let refused = copy.wait().expect_err("a copy waited for with no budget");
        assert!(
            refused.0.starts_with(
                "tensor group fenced: rank 0's snapshot copy did not complete within 0 ms"
            ),
            "{}",
            refused.0
        );
        assert_eq!(group.fenced().as_deref(), Some(refused.0.as_str()));
        assert_eq!(group.step(&row(0), 1), Err(refused.clone()));
        assert_eq!(group.snapshot_slot(0).map(drop), Err(refused.clone()));
        assert_eq!(copy.wait(), Err(refused));
        // the group drains its cards before the page it may still be writing is freed
        drop(group);
        drop(pinned);
    }

    /// **A group's asynchronous restore is its synchronous restore**: at several cuts of seat 0's prompt, the page
    /// read at the cut is queued back into the seat (which stepped on past the cut) without waiting, and the row at
    /// the cut and three decode rows are queued right behind the copy, before it is waited for; their logits equal,
    /// bit for bit, those of the seat restored synchronously and stepped the same rows, and those of the seat stepped
    /// there cold. Then **a restore that runs out of its budget fences the group by name**: the copy is waited for
    /// with a zero budget the moment it is queued, the refusal names rank 0's restore, and every later call refuses
    /// with the same words.
    fn async_restore(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let mut group = group(&cards, Duration::from_secs(5), None);
        let pinned = group.pinned_page().expect("pinned page");
        let decode = |position: u32| {
            [StepRow {
                slot: 0,
                token: 3000 + position,
                position,
            }]
        };
        for (cut, then) in [(1u32, 2u32), (5, 7), (17, 20), (40, 19)] {
            group.reset_slot(0).expect("reset");
            for position in 0..cut {
                group.step(&row(position), 1).expect("prompt");
            }
            group
                .snapshot_slot_async(0, &pinned)
                .expect("queued")
                .wait()
                .expect("the page");
            // the cold rows: the cut's own and three decode rows
            let mut cold = Vec::new();
            group.step(&row(cut), 1).expect("cold");
            cold.push(group.logits(0).expect("logits"));
            for position in cut + 1..cut + 4 {
                group.step(&decode(position), 1).expect("cold decode");
                cold.push(group.logits(0).expect("logits"));
            }
            for position in cut + 4..cut + then + 4 {
                group.step(&row(position), 1).expect("past the cut");
            }
            let mut synchronous = Vec::new();
            group.restore_slot(0, pinned.as_slice()).expect("restore");
            group.step(&row(cut), 1).expect("hit");
            synchronous.push(group.logits(0).expect("logits"));
            for position in cut + 1..cut + 4 {
                group.step(&decode(position), 1).expect("hit decode");
                synchronous.push(group.logits(0).expect("logits"));
            }
            // the steps go behind the queued copy; the logits are read only after the last of them is queued
            let restore = group.restore_slot_async(0, &pinned).expect("queued");
            group.step(&row(cut), 1).expect("queued hit");
            let mut queued = vec![group.logits(0).expect("logits")];
            for position in cut + 1..cut + 4 {
                group.step(&decode(position), 1).expect("queued decode");
                queued.push(group.logits(0).expect("logits"));
            }
            restore.wait().expect("the restore completes");
            for (step, ((a, b), c)) in queued.iter().zip(&synchronous).zip(&cold).enumerate() {
                assert!(
                    a.iter()
                        .zip(b)
                        .zip(c)
                        .all(|((a, b), c)| a.to_bits() == b.to_bits() && a.to_bits() == c.to_bits()),
                    "cut {cut}, step {step}: the asynchronously restored seat answers other logits"
                );
            }
            eprintln!(
                "cards {ordinals:?}, cut {cut}: asynchronous restore == synchronous restore == cold over 4 steps"
            );
        }
        let mut restore = group.restore_slot_async(0, &pinned).expect("queued");
        restore.budget = Duration::ZERO;
        let refused = restore
            .wait()
            .expect_err("a restore waited for with no budget");
        assert!(
            refused.0.starts_with(
                "tensor group fenced: rank 0's snapshot restore did not complete within 0 ms"
            ),
            "{}",
            refused.0
        );
        assert_eq!(group.fenced().as_deref(), Some(refused.0.as_str()));
        assert_eq!(group.step(&row(0), 1), Err(refused.clone()));
        assert_eq!(
            group.restore_slot_async(0, &pinned).map(drop),
            Err(refused.clone())
        );
        assert_eq!(restore.wait(), Err(refused));
        // the group drains its cards before the page it may still be reading is freed
        drop(group);
        drop(pinned);
    }

    /// **A rank of a tensor group pins no staging bank**: a group is offered no image word (groups 30, 43 and 44 are a
    /// card's), so the two page-locked banks of a one-card engine's transfer side are not made on any rank, while the
    /// same model on one card holds them.
    ///
    /// **Mutation.** Every engine makes its banks: each rank pins two.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_tensor_groups_ranks_pin_no_staging_bank() {
        let Some(ordinals) = cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals[..2]
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        {
            let group = group(&cards, Duration::from_secs(5), None);
            for (rank, engine) in group.ranks.iter().enumerate() {
                assert_eq!(engine.staging_banks(), 0, "rank {rank}");
            }
        }
        let mut file = GgufFile::open(test_model()).expect("model");
        let one = Engine::from_gguf(&cards[0], &mut file, LIMITS, Some(LAYERS)).expect("one card");
        assert_eq!(
            one.staging_banks(),
            tenta_pool_runtime::transfer::STREAM_BANKS,
            "the one-card engine"
        );
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn an_async_group_restore_is_the_synchronous_restore_and_a_late_restore_fences() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        async_restore(&cards[..2]);
        if cards.len() > 2 {
            async_restore(&cards);
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn an_async_group_snapshot_is_the_synchronous_page_and_a_late_copy_fences() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        async_snapshot(&cards[..2]);
        if cards.len() > 2 {
            async_snapshot(&cards);
        }
    }

    /// One direction's rate by `cuMemcpyPeer` alone: [`REFERENCE_BYTES`] copies, the best of five after one untimed.
    fn direct_rate(
        from: &Arc<Card>,
        to: &Arc<Card>,
        source: &DeviceBuffer,
        destination: &DeviceBuffer,
    ) -> f64 {
        let mut best = Duration::MAX;
        for round in 0..6 {
            let start = Instant::now();
            destination
                .copy_from(source, REFERENCE_BYTES)
                .expect("copy");
            to.synchronize().expect("synchronize");
            from.synchronize().expect("synchronize");
            if round > 0 {
                best = best.min(start.elapsed());
            }
        }
        REFERENCE_BYTES as f64 / best.as_secs_f64()
    }

    const REFERENCE_BYTES: usize = 256 << 20;

    /// **The seal's link figures are the links' own**: after the cards idle (their links trained down), every pair's
    /// [`TensorGroup::<Engine>::measure_links`] rate is within a factor of 1.5 of a direct 256 MiB `cuMemcpyPeer` measurement
    /// of the same pair (the slower direction), and the measurement takes under a second. What a 32 MiB copy on the
    /// idle cards moves, before anything wakes them, is printed beside it.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID), idles them 20 s"]
    fn measured_links_match_a_direct_peer_copy() {
        let Some(ordinals) = cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        for a in &cards {
            for b in &cards {
                if !Arc::ptr_eq(a, b) {
                    a.enable_peer_access(b).expect("peer access");
                }
            }
        }
        let buffers: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| card.alloc(REFERENCE_BYTES).unwrap())
            .collect();
        std::thread::sleep(Duration::from_secs(20));
        let idle = {
            let start = Instant::now();
            buffers[1].copy_from(&buffers[0], LINK_PROBE_BYTES).unwrap();
            cards[1].synchronize().unwrap();
            cards[0].synchronize().unwrap();
            LINK_PROBE_BYTES as f64 / start.elapsed().as_secs_f64()
        };
        let started = Instant::now();
        let links = crate::tp::measure_links(&cards).expect("links");
        let took = started.elapsed();
        eprintln!(
            "cards {ordinals:?}: idle 32 MiB copy {:.2} GB/s; measure_links took {:.0} ms",
            idle / 1e9,
            took.as_secs_f64() * 1e3
        );
        assert!(took < Duration::from_secs(1), "{took:?}");
        assert_eq!(links.len(), cards.len() * (cards.len() - 1) / 2);
        for link in &links {
            let (a, b) = (link.rank_a, link.rank_b);
            let direct = direct_rate(&cards[a], &cards[b], &buffers[a], &buffers[b])
                .min(direct_rate(&cards[b], &cards[a], &buffers[b], &buffers[a]));
            let measured = link.bytes_per_second as f64;
            eprintln!(
                "link {}-{}: measured {:.2} GB/s latency {:.1} us; direct 256 MiB {:.2} GB/s",
                ordinals[a],
                ordinals[b],
                measured / 1e9,
                link.latency_ns as f64 / 1e3,
                direct / 1e9
            );
            assert!(
                measured * 1.5 >= direct && measured <= direct * 1.5,
                "link {a}-{b}: {measured} against {direct} bytes a second"
            );
        }
    }

    /// **A tensor rank without the one-row attention takes the key-split prompt kernel, and a row's bits do not depend on
    /// the chunk it sits in**: the group of a model whose ranks hold no one-row tensor-core attention (as a query group of
    /// more than 16 heads a key head has none) turns the half-probability prompt attention on, which on a tensor rank is
    /// `paged_flash_split_f16` and its combine over the whole pass; a prompt of 320 tokens as one chunk and as chunks of
    /// 128 and 192 gives the same finite logits of its last row.
    fn key_split_prompt_rows_are_chunk_invariant(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 32,
            max_blocks: 32,
            max_rows: 512,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let tables = vec![(0..32).collect::<Vec<u32>>()];
        let last_row = |chunks: &[u32]| -> Vec<u32> {
            let mut group = stream_group(&cards, limits, &tables, false);
            for rank in &mut group.ranks {
                rank.drop_one_row_attention();
            }
            group
                .set_half_prompt_attention(true)
                .expect("half prompt attention");
            assert!(group.half_prompt_attention());
            let mut at = 0;
            for (index, chunk) in chunks.iter().enumerate() {
                let last = index + 1 == chunks.len();
                group
                    .step_prompt(&seat_rows(0, at, *chunk), *chunk as usize, !last)
                    .expect("prompt chunk");
                at += chunk;
            }
            let logits = group
                .logits(*chunks.last().expect("a chunk") as usize - 1)
                .expect("logits");
            assert!(logits.iter().all(|v| v.is_finite()), "finite logits");
            logits.iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(
            last_row(&[320]),
            last_row(&[128, 192]),
            "cards {ordinals:?}: the last row of one chunk and of two"
        );
    }

    /// The logits of every row a script of prompt chunks and decode steps reads, and every seat's state page at its
    /// end, over a group whose ranks run on `cards` in that order: two seats together, then seat 0 alone.
    fn placed_group_answers(cards: &[Arc<Card>]) -> (Vec<Vec<u32>>, Vec<Vec<u8>>) {
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 8,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut group = stream_group(cards, limits, &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]], false);
        let bits = |logits: Vec<f32>| logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let mut rows = Vec::new();
        let together = [seat_rows(0, 0, 24), seat_rows(1, 0, 24)].concat();
        group
            .step_prompt(&together, 24, false)
            .expect("prompt of two seats");
        rows.push(bits(group.logits(23).expect("logits")));
        rows.push(bits(group.logits(47).expect("logits")));
        for position in 24..27 {
            let step = [seat_rows(0, position, 1), seat_rows(1, position, 1)].concat();
            group.step(&step, 1).expect("decode of two seats");
            rows.push(bits(group.logits(0).expect("logits")));
            rows.push(bits(group.logits(1).expect("logits")));
        }
        for position in 27..30 {
            group
                .step(&seat_rows(0, position, 1), 1)
                .expect("decode alone");
            rows.push(bits(group.logits(0).expect("logits")));
        }
        let states = (0..2)
            .map(|slot| group.snapshot_slot(slot).expect("state page"))
            .collect();
        (rows, states)
    }

    /// **The order a group's ranks are placed on its cards moves no bit**: the same script over the cards in the host's
    /// order and in the order [`crate::plugin::rank_order`] chooses from NVML's levels (or, where that is the
    /// host's, ranks 1.. reversed) answers every row's logits and both seats' state pages bit for bit, two seats in a
    /// pass and one alone; the rows are finite. **Mutation caught:** a rank's shards placed by its card's ordinal, not
    /// by its rank.
    fn placed_ranks_answer_the_hosts_bits(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let addresses: Vec<(u32, u32, u32)> = cards
            .iter()
            .map(|card| {
                let info = card.info();
                (info.pci_domain, info.pci_bus, info.pci_device)
            })
            .collect();
        let host: Vec<usize> = (0..cards.len()).collect();
        let mut order = crate::plugin::rank_order(
            cards.len(),
            crate::driver::nvml_topology_levels(&addresses).as_deref(),
        );
        if order == host {
            order[1..].reverse();
        }
        let placed: Vec<Arc<Card>> = order.iter().map(|&i| Arc::clone(&cards[i])).collect();
        let (host_rows, host_states) = placed_group_answers(&cards);
        let (placed_rows, placed_states) = placed_group_answers(&placed);
        assert!(
            host_rows
                .iter()
                .flatten()
                .all(|&v| f32::from_bits(v).is_finite()),
            "finite rows"
        );
        assert_eq!(host_rows.len(), placed_rows.len());
        for (index, (a, b)) in host_rows.iter().zip(&placed_rows).enumerate() {
            assert!(
                a == b,
                "cards {ordinals:?}, order {order:?}: row {index} differs"
            );
        }
        for (slot, (a, b)) in host_states.iter().zip(&placed_states).enumerate() {
            assert!(
                a == b,
                "cards {ordinals:?}, order {order:?}: seat {slot}'s state page differs"
            );
        }
        eprintln!(
            "cards {ordinals:?}, order {order:?}: {} rows and {} state pages of {} bytes equal",
            host_rows.len(),
            host_states.len(),
            host_states[0].len()
        );
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_groups_rank_order_moves_no_bit() {
        let Some(cards) = cards_or_skip(4) else {
            return;
        };
        placed_ranks_answer_the_hosts_bits(&cards[..4]);
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_rank_without_the_one_row_attention_answers_one_row_in_any_chunk() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        key_split_prompt_rows_are_chunk_invariant(&cards[..2]);
        if cards.len() > 2 {
            key_split_prompt_rows_are_chunk_invariant(&cards);
        }
    }

    /// A step of a streaming test script: rows of `per_seat` a seat (a decode step, prompt chunks).
    struct ScriptStep {
        rows: Vec<StepRow>,
        per_seat: usize,
        /// A verify pass of the rows (each seat's rows one run, every row's logits read) and the tokens each pending run
        /// keeps after it.
        verify: Option<Vec<(u32, usize)>>,
        /// A mixed pass of the rows (each seat's rows one run, the last row of every run read).
        mixed: bool,
    }

    /// Runs a script's step on `group`: a pass of rows, or a verify pass of runs.
    fn take_step(group: &mut TensorGroup<Engine>, step: &ScriptStep) -> R<()> {
        if step.mixed {
            let mut runs: Vec<(u32, u32, Vec<u32>)> = Vec::new();
            for row in &step.rows {
                match runs.last_mut() {
                    Some(run) if run.0 == row.slot => run.2.push(row.token),
                    _ => runs.push((row.slot, row.position, vec![row.token])),
                }
            }
            let mixed: Vec<crate::engine::MixedRun<'_>> = runs
                .iter()
                .map(|(slot, first, tokens)| crate::engine::MixedRun {
                    slot: *slot,
                    first: *first,
                    tokens,
                    // the scripts' one-row runs are decode rows, every longer run prompt rows
                    decode: tokens.len() == 1,
                })
                .collect();
            let mut head_rows = Vec::new();
            let mut at = 0;
            for run in &runs {
                at += run.2.len() as u32;
                head_rows.push(at - 1);
            }
            return group.step_runs(&mixed, &head_rows);
        }
        if step.verify.is_none() {
            return group.step(&step.rows, step.per_seat);
        }
        let mut runs: Vec<SpeculativeRun> = Vec::new();
        for row in &step.rows {
            match runs.last_mut() {
                Some(run) if run.slot == row.slot => run.tokens.push(row.token),
                _ => runs.push(SpeculativeRun {
                    slot: row.slot,
                    first: row.position,
                    tokens: vec![row.token],
                }),
            }
        }
        group.verify_step(&runs)
    }

    /// Commits a verify step's pending runs once its logits are read; nothing for a pass of rows.
    fn finish_step(group: &mut TensorGroup<Engine>, step: &ScriptStep) -> R<()> {
        step.verify
            .as_ref()
            .map_or(Ok(()), |kept| group.commit_verified(kept))
    }

    /// A streaming test: the group's limits, every seat's block table, the resident prefix and the ring of the streamed
    /// run, and the steps both runs take.
    struct StreamScript {
        name: &'static str,
        limits: EngineLimits,
        tables: Vec<Vec<u32>>,
        resident_blocks: u32,
        ring_slots: u32,
        steps: Vec<ScriptStep>,
    }

    /// A group over `cards` of the model's first [`LAYERS`] layers at `limits`, every seat's table as given.
    fn stream_group(
        cards: &[Arc<Card>],
        limits: EngineLimits,
        tables: &[Vec<u32>],
        verify: bool,
    ) -> TensorGroup<Engine> {
        let path = test_model();
        let shape = Engine::shape_of(&GgufFile::open(&path).expect("model")).expect("shape");
        let exchanges = exchange::flag_group_with(
            cards,
            exchange_capacity(&shape, &limits),
            5_000_000_000,
            None,
            exchange::variant(cards.len()),
            exchange::ExchangeWire::F32,
        )
        .expect("exchanges");
        let mut group =
            TensorGroup::<Engine>::load_over(cards, &path, shape, limits, Some(LAYERS), exchanges)
                .expect("group");
        for (slot, ids) in tables.iter().enumerate() {
            group.set_table_row(slot, ids).expect("table row");
        }
        if verify {
            group.enable_verify(limits.verify_lanes).expect("verify");
        }
        group
    }

    /// The rows of seat `slot` from `first`, `count` of them.
    fn seat_rows(slot: u32, first: u32, count: u32) -> Vec<StepRow> {
        (first..first + count)
            .map(|position| StepRow {
                slot,
                token: 760 + position + 131 * slot,
                position,
            })
            .collect()
    }

    /// The logits rows a step answers: each seat's last row of a prompt pass, every row of a decode step.
    fn step_logits(group: &TensorGroup<Engine>, step: &ScriptStep) -> Vec<Vec<u32>> {
        if step.mixed {
            let mut seats = step.rows.iter().map(|row| row.slot).collect::<Vec<_>>();
            seats.dedup();
            return (0..seats.len())
                .map(|run| {
                    group
                        .logits(run)
                        .expect("logits")
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                })
                .collect();
        }
        (0..step.rows.len() / step.per_seat)
            .map(|seat| {
                group
                    .logits(seat * step.per_seat + step.per_seat - 1)
                    .expect("logits")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect()
    }

    /// **A context larger than the cards' device share streams, and its rows are the resident run's**: the group runs
    /// the script's steps once with every block resident and once with only the script's resident prefix of the pool
    /// on every rank and the other blocks in registered host memory, staged through two rings on a copy stream, every
    /// attention (decode rows, prompt tiles, rows across a doubling of the split) dispatched in a resident span and a
    /// ring span of each row's splits. Every step's logits are equal bit for bit, and the host store at the end holds,
    /// for every attention layer of every rank, the blocks past the prefix as the resident run's pools do (so every
    /// key and value every row of every step wrote, and through the second attention layer every row's attention of
    /// the first, is the resident run's).
    #[allow(clippy::too_many_lines)]
    fn streamed_rows_are_resident_rows(ordinals: &[u32], script: &StreamScript) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let name = script.name;
        let (resident_blocks, pool_blocks) =
            (script.resident_blocks, script.limits.pool_blocks as u32);
        let verify = script.steps.iter().any(|step| step.verify.is_some());
        let mut resident = stream_group(&cards, script.limits, &script.tables, verify);
        let mut expected = Vec::new();
        let mut resident_times = Vec::new();
        for step in &script.steps {
            let started = Instant::now();
            take_step(&mut resident, step).expect("resident step");
            resident_times.push(started.elapsed());
            expected.push(step_logits(&resident, step));
            finish_step(&mut resident, step).expect("resident commit");
        }
        // what the resident pools hold of the blocks past the resident prefix, per rank
        let blocks: Vec<u32> = (resident_blocks..pool_blocks).collect();
        let (images, arena) = {
            let mut images = Vec::new();
            for rank in &resident.ranks {
                let mut image =
                    vec![0_u8; usize::try_from(rank.kv_image_bytes(blocks.len())).expect("image")];
                rank.export_blocks(&blocks, 0, &mut image).expect("export");
                images.push(image);
            }
            (
                images,
                (resident.ranks[0].pool_block_bytes_per_layer() / 2) as usize,
            )
        };
        drop(resident);
        // the streamed group's pool is its resident part; the blocks past it stream
        let mut streamed = stream_group(
            &cards,
            EngineLimits {
                pool_blocks: resident_blocks as usize,
                ..script.limits
            },
            &script.tables,
            verify,
        );
        // a seat past the ring steps at most 256 rows
        let part_rows = script.limits.max_rows.min(256) as u32;
        for rank in &mut streamed.ranks {
            let ring_slots = script_ring(rank, script);
            rank.enable_streaming(script.limits.pool_blocks, ring_slots, part_rows, true)
                .expect("streaming");
        }
        for (rank, b) in streamed.ranks.iter().enumerate() {
            let ring_slots = script_ring(b, script);
            assert_eq!(
                b.streamed_host_capacity(),
                b.streamed_host_charge(resident_blocks),
                "rank {rank}: the registered host bytes are the figure the host charges"
            );
            // the working set of the rank's shape (the slice's layers) under the same cut reports the bytes the rank
            // registered
            let rank_shape = crate::engine::EngineShape {
                layers: LAYERS,
                ..*b.shape()
            };
            let reported = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::Seats,
                &crate::plugin::shape_repr_of(&rank_shape),
                (
                    script.limits.seats as u64,
                    (script.limits.max_blocks * 16) as u64,
                    256,
                ),
                4,
                None,
                None,
                Some(cards[rank].info().compute_capability),
                Some(crate::plugin::StreamedCut {
                    pool_blocks: pool_blocks.into(),
                    resident_blocks: resident_blocks.into(),
                    ring_slots,
                    part_rows,
                    kv_e4m3: false,
                    stage_slots: 0,
                    lane_bytes: 0,
                    spill_set_blocks: 0,
                }),
                cards[rank].info().integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            // the host part beside the store: the ids' block tables and the engine's page-locked buffers
            let beside = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::Seats,
                &crate::plugin::shape_repr_of(&rank_shape),
                (
                    script.limits.seats as u64,
                    (script.limits.max_blocks * 16) as u64,
                    256,
                ),
                4,
                None,
                None,
                Some(cards[rank].info().compute_capability),
                None,
                cards[rank].info().integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            // the card bytes beside the pools are the figure the working set charges for the rank's own limits
            assert_eq!(
                b.streamed_device_bytes(),
                crate::engine::streamed_device_bytes(
                    b.shape(),
                    b.limits(),
                    (
                        crate::engine::target_of(&cards[rank]).expect("target"),
                        false
                    ),
                    (ring_slots, part_rows),
                ),
                "rank {rank}: the card bytes streaming holds are the figure the working set charges"
            );
            assert_eq!(
                b.streamed_host_capacity() + beside,
                reported,
                "rank {rank}: the registered host bytes and the host part beside the store are the working set's host_held_bytes"
            );
            assert!(b.streamed_host_capacity() > 0, "rank {rank}: a store");
        }
        let mut streamed_times = Vec::new();
        for (index, step) in script.steps.iter().enumerate() {
            let started = Instant::now();
            take_step(&mut streamed, step).unwrap_or_else(|error| {
                panic!("{name}, cards {ordinals:?}: streamed step {index}: {error:?}")
            });
            streamed_times.push(started.elapsed());
            assert_eq!(
                step_logits(&streamed, step),
                expected[index],
                "{name}, cards {ordinals:?}: the logits of step {index} ({} rows of {} a seat from position {})",
                step.rows.len(),
                step.per_seat,
                step.rows[0].position
            );
            finish_step(&mut streamed, step).expect("streamed commit");
        }
        for (rank, b) in streamed.ranks.iter().enumerate() {
            assert_eq!(
                b.streamed_tail_rows() > 0,
                tables_hold_a_tail(script),
                "{name}, rank {rank}: a seat with a resident block after a host block attends a resident tail in place"
            );
        }
        // the time of the steps of each kind: prompt passes (more than one row a seat), decode steps, verify passes
        let kind_of =
            |step: &ScriptStep| match (step.mixed, step.verify.is_some(), step.per_seat > 1) {
                (true, _, _) => 3,
                (false, true, _) => 2,
                (false, false, true) => 0,
                (false, false, false) => 1,
            };
        let sum = |times: &[Duration], kind: usize| -> (f64, usize) {
            let mut total = 0.0;
            let mut count = 0;
            for (time, step) in times.iter().zip(&script.steps) {
                if kind_of(step) == kind {
                    total += time.as_secs_f64() * 1e3;
                    count += 1;
                }
            }
            (total, count)
        };
        for (index, kind) in [
            "prompt passes",
            "decode steps",
            "verify passes",
            "mixed passes",
        ]
        .into_iter()
        .enumerate()
        {
            let ((resident_ms, count), (streamed_ms, _)) =
                (sum(&resident_times, index), sum(&streamed_times, index));
            if count > 0 {
                eprintln!(
                    "{name}, cards {ordinals:?}: {count} {kind}, {resident_blocks} of {pool_blocks} blocks resident: \
                     every row equal; resident {resident_ms:.1} ms, streamed {streamed_ms:.1} ms in all"
                );
            }
        }
        // the host store holds, for every attention layer, the blocks past the resident prefix as the resident pools did
        for (rank, (image, b)) in images.iter().zip(&streamed.ranks).enumerate() {
            let part = blocks.len() * arena;
            for layer in 0..image.len() / (2 * part) {
                let (keys, values) = b
                    .streamed_host(layer, blocks.len())
                    .expect("the host store");
                assert_eq!(
                    image[layer * 2 * part..layer * 2 * part + part],
                    keys[..part],
                    "{name}, rank {rank} layer {layer}: the keys the host holds"
                );
                assert_eq!(
                    image[layer * 2 * part + part..(layer + 1) * 2 * part],
                    values[..part],
                    "{name}, rank {rank} layer {layer}: the values the host holds"
                );
            }
        }
    }

    /// Whether a seat of the script holds a resident block after a host block (the room road spills a seat's oldest
    /// blocks): its steps past that block's split attend a resident tail in place. A table's trailing zeros are its
    /// padding past the seat's blocks, not blocks of it.
    fn tables_hold_a_tail(script: &StreamScript) -> bool {
        script.tables.iter().any(|table| {
            let used = table
                .iter()
                .rposition(|id| *id != 0)
                .map_or(0, |last| last + 1);
            let table = &table[..used];
            table
                .iter()
                .position(|id| *id >= script.resident_blocks)
                .is_some_and(|host| table[host..].iter().any(|id| *id < script.resident_blocks))
        })
    }

    /// Two seats stretched into the host store as the room road leaves them (its oldest blocks spilled first), over a
    /// pool whose first 170 blocks are resident: seat 0 holds 101 host blocks (1,616 positions, not a whole number of
    /// its split) then 99 resident ones, seat 1 a resident prefix of 10 blocks, 30 host blocks and 60 resident ones.
    /// Prompt chunks of 256 rows (seat 0's across its last host block into its tail, seat 1's across both of its
    /// boundaries), decode steps of both seats together, a later prompt chunk of seat 0 inside its tail, and (with
    /// `verify`) rounds of a verify pass of both seats and a decode step. A ring of `ring_slots`: 160 holds every step in
    /// one round, 24 cuts seat 0's span into parts, the tail attended after the last.
    fn tail_script(ring_slots: u32, verify: bool) -> StreamScript {
        let seat0: Vec<u32> = (170..271).chain(0..99).collect();
        let seat1: Vec<u32> = (99..109).chain(271..301).chain(109..169).collect();
        let pass = |rows: Vec<StepRow>, per_seat: usize| ScriptStep {
            rows,
            per_seat,
            verify: None,
            mixed: false,
        };
        let mut steps = Vec::new();
        let mut at = [0_u32; 2];
        for (seat, chunks) in [(0_usize, &[256_u32; 7][..]), (1, &[160, 256, 240][..])] {
            for &chunk in chunks
                .iter()
                .chain(if seat == 0 { &[48_u32][..] } else { &[][..] })
            {
                steps.push(pass(
                    seat_rows(seat as u32, at[seat], chunk),
                    chunk as usize,
                ));
                at[seat] += chunk;
            }
        }
        // seat 0 at 1,840 positions (its tail from the first split boundary at or past 1,616), seat 1 at 656 (past 640)
        for _ in 0..64 {
            steps.push(pass(
                (0..2)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], 1))
                    .collect(),
                1,
            ));
            for position in &mut at {
                *position += 1;
            }
        }
        steps.push(pass(seat_rows(0, at[0], 256), 256));
        at[0] += 256;
        if verify {
            for round in 0..24_usize {
                let lengths = [5_u32, 4];
                let kept = [round % 5 + 1, (round + 1) % 4 + 1];
                steps.push(ScriptStep {
                    rows: (0..2)
                        .flat_map(|seat| seat_rows(seat as u32, at[seat], lengths[seat]))
                        .collect(),
                    per_seat: 1,
                    verify: Some(vec![(0, kept[0]), (1, kept[1])]),
                    mixed: false,
                });
                for seat in 0..2 {
                    at[seat] += kept[seat] as u32;
                }
                steps.push(pass(
                    (0..2)
                        .flat_map(|seat| seat_rows(seat as u32, at[seat], 1))
                        .collect(),
                    1,
                ));
                for position in &mut at {
                    *position += 1;
                }
            }
        }
        StreamScript {
            name: match (ring_slots < 160, verify) {
                (false, false) => "two seats with resident tails",
                (true, false) => "two seats with resident tails, one past the ring",
                (false, true) => "two seats with resident tails, verify passes",
                (true, true) => "two seats with resident tails past the ring, verify passes",
            },
            limits: EngineLimits {
                seats: 2,
                pool_blocks: 301,
                max_blocks: 200,
                max_rows: 256,
                verify_lanes: 2,
                state_pages: 0,
                attention_accumulate: None,
            },
            tables: [seat0, seat1]
                .into_iter()
                .map(|mut table| {
                    table.resize(200, 0);
                    table
                })
                .collect(),
            resident_blocks: 170,
            ring_slots,
            steps,
        }
    }

    /// [`tail_script`]'s seats, prompt chunks and decode steps, then 20 mixed passes of a decode row of seat 0 and a
    /// prompt run of 16 rows of seat 1 (on a group origin of the prompt delta rule), both seats attending their tails,
    /// each run's last row read.
    fn tail_mixed_script(ring_slots: u32) -> StreamScript {
        let mut script = tail_script(ring_slots, false);
        script.name = if ring_slots < 160 {
            "two seats with resident tails in mixed passes, one past the ring"
        } else {
            "two seats with resident tails in mixed passes"
        };
        let mut at = [2_160_u32, 720];
        for (seat, next) in at.iter().enumerate() {
            let reached = script
                .steps
                .iter()
                .flat_map(|step| &step.rows)
                .filter(|row| row.slot == seat as u32)
                .map(|row| row.position + 1)
                .max();
            assert_eq!(
                reached,
                Some(*next),
                "seat {seat} goes on where tail_script left it"
            );
        }
        let lengths = [1_u32, 16];
        for _ in 0..20 {
            script.steps.push(ScriptStep {
                rows: (0..2)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], lengths[seat]))
                    .collect(),
                per_seat: 1,
                verify: None,
                mixed: true,
            });
            for seat in 0..2 {
                at[seat] += lengths[seat];
            }
        }
        script
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn streamed_seats_with_resident_tails_answer_the_resident_seats_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        for script in [
            tail_script(160, false),
            tail_script(24, false),
            tail_script(160, true),
            tail_script(24, true),
            tail_mixed_script(160),
            tail_mixed_script(24),
        ] {
            streamed_rows_are_resident_rows(&cards[..2], &script);
            if cards.len() > 2 {
                streamed_rows_are_resident_rows(&cards, &script);
            }
        }
    }

    /// The streaming test's single seat: [`STREAM_BLOCKS`] blocks (1,536 positions), the first 13 resident (208
    /// positions, not a whole number of the split of 64).
    const STREAM_BLOCKS: usize = 96;

    /// One seat through [`STREAM_BLOCKS`] blocks: prompt chunks of ragged lengths (the first one wholly resident, the
    /// second across the end of the resident prefix, the later ones past it), decode steps between them (sixteen at a
    /// time, so every prompt chunk starts on a group origin of the prompt delta rule) and after them to the end of the
    /// context; the resident block the ring span starts at (the prefix is not a whole number of splits)
    /// is staged from the layer's pool every step, and written back when written.
    fn one_seat_script() -> StreamScript {
        let mut steps = Vec::new();
        let mut at = 0;
        let sixteen = [1_u32; 16];
        let chunks = [192_u32, 144]
            .into_iter()
            .chain(sixteen)
            .chain([32, 304])
            .chain(sixteen)
            .chain([256, 112]);
        for chunk in chunks {
            steps.push(ScriptStep {
                rows: seat_rows(0, at, chunk),
                per_seat: chunk as usize,
                verify: None,
                mixed: false,
            });
            at += chunk;
        }
        while at < STREAM_BLOCKS as u32 * 16 {
            steps.push(ScriptStep {
                rows: seat_rows(0, at, 1),
                per_seat: 1,
                verify: None,
                mixed: false,
            });
            at += 1;
        }
        StreamScript {
            name: "one seat, prompt chunks and decode",
            limits: EngineLimits {
                seats: 1,
                pool_blocks: STREAM_BLOCKS,
                max_blocks: STREAM_BLOCKS,
                max_rows: 320,
                verify_lanes: 1,
                state_pages: 0,
                attention_accumulate: None,
            },
            tables: vec![(0..STREAM_BLOCKS as u32).collect()],
            resident_blocks: 13,
            ring_slots: 96,
            steps,
        }
    }

    /// One seat through 300 blocks (4,800 positions), the first 101 resident (not a whole number of any split): prompt
    /// chunks of up to 1,008 rows (the fourth across the end of the prefix), decode steps across position 4,096 where the
    /// split of a rank of one or two key heads doubles (its rows run the decode attention in runs of the same ring split),
    /// and decode steps on both sides of the doubling; decode steps come sixteen or thirty-two at a time, so every prompt
    /// chunk starts on a group origin of the prompt delta rule.
    fn doubling_script() -> StreamScript {
        let mut steps = Vec::new();
        let mut at = 0;
        let decode = |count: usize| std::iter::repeat_n(1_u32, count);
        let chunks = [512_u32, 512, 512, 512, 304]
            .into_iter()
            .chain(decode(16))
            .chain([688, 1008, 16])
            .chain(decode(32))
            .chain([96])
            .chain(decode(16))
            .chain([576]);
        for chunk in chunks {
            steps.push(ScriptStep {
                rows: seat_rows(0, at, chunk),
                per_seat: chunk as usize,
                verify: None,
                mixed: false,
            });
            at += chunk;
        }
        assert_eq!(at, 300 * 16);
        StreamScript {
            name: "one seat across a doubling of the split",
            limits: EngineLimits {
                seats: 1,
                pool_blocks: 300,
                max_blocks: 300,
                max_rows: 1024,
                verify_lanes: 1,
                state_pages: 0,
                attention_accumulate: None,
            },
            tables: vec![(0..300).collect()],
            resident_blocks: 101,
            ring_slots: 224,
            steps,
        }
    }

    /// One seat through 300 blocks (4,800 positions), 16 resident, over a ring of 32 slots: prompt chunks while its span
    /// fits the ring (to 704 positions), then prompt chunks of 256 rows past it (one across the split's doubling at 4,096
    /// positions, whose rows run the one-row attention) to 4,552 positions, then decode steps to the end, its span growing
    /// to nearly nine times the ring and attended in parts of whole splits, one round each.
    fn past_the_ring_script() -> StreamScript {
        let mut steps = Vec::new();
        let mut at = 0;
        let mut chunks = vec![256_u32, 256, 192];
        let mut planned: u32 = chunks.iter().sum();
        while planned < 4_552 {
            let chunk = 256.min(4_552 - planned);
            chunks.push(chunk);
            planned += chunk;
        }
        for chunk in chunks {
            steps.push(ScriptStep {
                rows: seat_rows(0, at, chunk),
                per_seat: chunk as usize,
                verify: None,
                mixed: false,
            });
            at += chunk;
        }
        while at < 300 * 16 {
            steps.push(ScriptStep {
                rows: seat_rows(0, at, 1),
                per_seat: 1,
                verify: None,
                mixed: false,
            });
            at += 1;
        }
        StreamScript {
            name: "one seat past the ring",
            limits: EngineLimits {
                seats: 1,
                pool_blocks: 300,
                max_blocks: 300,
                max_rows: 256,
                verify_lanes: 1,
                state_pages: 0,
                attention_accumulate: None,
            },
            tables: vec![(0..300).collect()],
            resident_blocks: 16,
            ring_slots: 32,
            steps,
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_seat_past_the_ring_answers_the_resident_seats_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        let script = past_the_ring_script();
        streamed_rows_are_resident_rows(&cards[..2], &script);
        if cards.len() > 2 {
            streamed_rows_are_resident_rows(&cards, &script);
        }
    }

    /// Four seats over one pool whose first 48 blocks are resident: seat 0 a resident prefix of 16 blocks then host
    /// blocks, seat 1 host blocks alone, seat 2 resident blocks alone, seat 3 the first 48 blocks of seat 0's table
    /// (written by seat 0, read by both and staged once a step) then host blocks of its own. Prompt chunks of one seat, a
    /// batched prompt pass of a streamed and a resident seat, then decode steps of all four seats at once.
    fn several_seats_script() -> StreamScript {
        let seat0: Vec<u32> = (0..16).chain(48..128).collect();
        let seat1: Vec<u32> = (128..176).collect();
        let seat2: Vec<u32> = (16..48).collect();
        let seat3: Vec<u32> = seat0[..48].iter().copied().chain(176..216).collect();
        let pass = |rows: Vec<StepRow>, per_seat: usize| ScriptStep {
            rows,
            per_seat,
            verify: None,
            mixed: false,
        };
        let mut steps = vec![
            pass(seat_rows(0, 0, 256), 256),
            pass(seat_rows(0, 256, 512), 512),
            // every prompt pass starts each seat on a group origin of the prompt delta rule
            pass(seat_rows(1, 0, 304), 304),
            pass(seat_rows(2, 0, 208), 208),
            pass(
                seat_rows(1, 304, 96)
                    .into_iter()
                    .chain(seat_rows(2, 208, 96))
                    .collect(),
                96,
            ),
        ];
        for step in 0..200 {
            steps.push(pass(
                seat_rows(0, 768 + step, 1)
                    .into_iter()
                    .chain(seat_rows(1, 400 + step, 1))
                    .chain(seat_rows(2, 304 + step, 1))
                    .chain(seat_rows(3, 768 + step, 1))
                    .collect(),
                1,
            ));
        }
        StreamScript {
            name: "four seats, a shared prefix, resident and streamed together",
            limits: EngineLimits {
                seats: 4,
                pool_blocks: 216,
                max_blocks: 96,
                max_rows: 512,
                verify_lanes: 1,
                state_pages: 0,
                attention_accumulate: None,
            },
            tables: [seat0, seat1, seat2, seat3]
                .into_iter()
                .map(|mut table| {
                    table.resize(96, 0);
                    table
                })
                .collect(),
            resident_blocks: 48,
            ring_slots: 96,
            steps,
        }
    }

    /// [`several_seats_script`]'s seats and prompt chunks, then 40 rounds of a verify pass (runs of 5, 5, 1 and 4 tokens,
    /// the pending runs keeping 1 to 5 of theirs, so later rounds overwrite the rejected positions) and a decode step of
    /// all four seats.
    fn verify_script() -> StreamScript {
        let mut script = several_seats_script();
        script.name = "four seats, verify passes and their commits";
        script.limits.verify_lanes = 4;
        script.steps.truncate(5);
        let mut at = [768_u32, 400, 304, 768];
        for round in 0..40_usize {
            let lengths = [5_u32, 5, 1, 4];
            let kept = [round % 5 + 1, (round + 2) % 5 + 1, 1, (round + 1) % 4 + 1];
            let rows: Vec<StepRow> = (0..4)
                .flat_map(|seat| seat_rows(seat as u32, at[seat], lengths[seat]))
                .collect();
            let commits: Vec<(u32, usize)> = (0..4)
                .filter(|seat| lengths[*seat] > 1)
                .map(|seat| (seat as u32, kept[seat]))
                .collect();
            script.steps.push(ScriptStep {
                rows,
                per_seat: 1,
                verify: Some(commits),
                mixed: false,
            });
            for seat in 0..4 {
                at[seat] += kept[seat] as u32;
            }
            script.steps.push(ScriptStep {
                rows: (0..4)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], 1))
                    .collect(),
                per_seat: 1,
                verify: None,
                mixed: false,
            });
            for position in &mut at {
                *position += 1;
            }
        }
        script
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn streamed_verify_passes_answer_the_resident_verify_passes_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        let script = verify_script();
        streamed_rows_are_resident_rows(&cards[..2], &script);
        if cards.len() > 2 {
            streamed_rows_are_resident_rows(&cards, &script);
        }
    }

    /// [`several_seats_script`] over a ring of 48 slots: every seat's own step fits it (at most 45 blocks), but the
    /// four-seat decode steps read up to some 100 distinct blocks, so each is cut into rounds of whole seats, staged and
    /// attended in turn in every attention layer.
    fn over_ring_script() -> StreamScript {
        let mut script = several_seats_script();
        script.name = "four seats over a ring smaller than their step";
        script.ring_slots = 48;
        script
    }

    /// [`several_seats_script`]'s seats and prompt chunks, then 20 mixed passes of a decode row of seat 0, a prompt run of
    /// 32 rows of seat 1, a decode row of seat 2 and a prompt run of 16 rows of seat 3 (each prompt run on a group origin
    /// of the prompt delta rule), each run's last row read; over a ring of `ring_slots` (96: one round a step, 48: the passes in rounds).
    fn mixed_script(ring_slots: u32) -> StreamScript {
        let mut script = several_seats_script();
        script.name = if ring_slots < 96 {
            "four seats in mixed passes over a ring smaller than their step"
        } else {
            "four seats in mixed passes"
        };
        script.ring_slots = ring_slots;
        script.steps.truncate(5);
        // seat 1's prompt runs reach 1,040 positions (65 blocks): its own host blocks past its 48, never the padding's
        // block 0 (seat 0's)
        script.tables[1][48..65].copy_from_slice(&(216..233).collect::<Vec<u32>>());
        script.limits.pool_blocks = 233;
        let mut at = [768_u32, 400, 304, 768];
        let lengths = [1_u32, 32, 1, 16];
        for _ in 0..20 {
            script.steps.push(ScriptStep {
                rows: (0..4)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], lengths[seat]))
                    .collect(),
                per_seat: 1,
                verify: None,
                mixed: true,
            });
            for seat in 0..4 {
                at[seat] += lengths[seat];
            }
        }
        script
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn streamed_mixed_passes_answer_the_resident_mixed_passes_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        for script in [mixed_script(96), mixed_script(48)] {
            streamed_rows_are_resident_rows(&cards[..2], &script);
            if cards.len() > 2 {
                streamed_rows_are_resident_rows(&cards, &script);
            }
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn several_streamed_seats_answer_the_resident_seats_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        for script in [several_seats_script(), over_ring_script()] {
            streamed_rows_are_resident_rows(&cards[..2], &script);
            if cards.len() > 2 {
                streamed_rows_are_resident_rows(&cards, &script);
            }
        }
    }

    /// The model's first [`LAYERS`] layers on one card at `limits`, every seat's table as given, the pools half precision
    /// or (`kv_e4m3`) E4M3 rows.
    fn card_engine(
        card: &Arc<Card>,
        limits: EngineLimits,
        tables: &[Vec<u32>],
        kv_e4m3: bool,
    ) -> Engine {
        let path = test_model();
        let mut file = GgufFile::open(&path).expect("model");
        let shape = Engine::shape_of(&file).expect("shape");
        let mut engine = Engine::from_source_in_kv(
            card,
            &shape,
            &mut GgufSource(&mut file),
            limits,
            Some(LAYERS),
            crate::emitter::kernels::recurrence::StateFormat::F32,
            kv_e4m3,
        )
        .expect("engine");
        for (slot, ids) in tables.iter().enumerate() {
            engine.set_table_row(slot, ids).expect("table row");
        }
        engine
    }

    /// **The ring a script streams through on `engine`'s card**: the script's slots, written for sm_86's splits (256
    /// positions on a whole card, 64 on a rank of one or two key heads), and never fewer than one split of the window's
    /// longest row on this card's target (a real plan's floor, `ring_floor`: sm_121a splits a long row at 1,024 positions),
    /// so a span past the ring is still attended in whole splits.
    fn script_ring(engine: &Engine, script: &StreamScript) -> u32 {
        let window = script.limits.max_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let split = engine.split_blocks_at(window).expect("the card's split");
        script
            .ring_slots
            .max(u32::try_from(split).expect("a split's blocks"))
    }

    /// [`streamed_rows_are_resident_rows`] on one card (an E4M3 pool too, under `kv_e4m3`): the script's steps on an
    /// engine of the slice with every block resident and on one with the script's resident prefix and the rest in the host
    /// store, every step's logits equal bit for bit, the host store equal to the resident pool past the prefix, and the
    /// registered host bytes the working set's `host_held_bytes` under the same cut.
    #[allow(clippy::too_many_lines)]
    fn streamed_card_rows_are_resident_rows(ordinal: u32, script: &StreamScript, kv_e4m3: bool) {
        let driver = Driver::load().expect("libcuda loads");
        let card = driver.open(ordinal).expect("open");
        let name = script.name;
        let pool = if kv_e4m3 { "E4M3" } else { "f16" };
        let (resident_blocks, pool_blocks) =
            (script.resident_blocks, script.limits.pool_blocks as u32);
        let logits_of = |engine: &Engine, step: &ScriptStep| -> Vec<Vec<u32>> {
            (0..step.rows.len() / step.per_seat)
                .map(|seat| {
                    engine
                        .logits(seat * step.per_seat + step.per_seat - 1)
                        .expect("logits")
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                })
                .collect()
        };
        let mut resident = card_engine(&card, script.limits, &script.tables, kv_e4m3);
        let mut expected = Vec::new();
        for step in &script.steps {
            resident
                .step(&step.rows, step.per_seat)
                .expect("resident step");
            expected.push(logits_of(&resident, step));
        }
        let blocks: Vec<u32> = (resident_blocks..pool_blocks).collect();
        let mut image =
            vec![0_u8; usize::try_from(resident.kv_image_bytes(blocks.len())).expect("image")];
        resident
            .export_blocks(&blocks, 0, &mut image)
            .expect("export");
        let arena = (resident.pool_block_bytes_per_layer() / 2) as usize;
        drop(resident);
        let mut streamed = card_engine(
            &card,
            EngineLimits {
                pool_blocks: resident_blocks as usize,
                ..script.limits
            },
            &script.tables,
            kv_e4m3,
        );
        let part_rows = script.limits.max_rows.min(256) as u32;
        let ring_slots = script_ring(&streamed, script);
        streamed
            .enable_streaming(script.limits.pool_blocks, ring_slots, part_rows, true)
            .expect("streaming");
        assert_eq!(
            streamed.streamed_device_bytes(),
            crate::engine::streamed_device_bytes(
                streamed.shape(),
                streamed.limits(),
                (crate::engine::target_of(&card).expect("target"), kv_e4m3),
                (ring_slots, part_rows),
            ),
            "{name}, {pool}: the card bytes streaming holds are the figure the working set charges"
        );
        let reported = crate::plugin::working_set_in_mode(
            tenta_cache::one_budget::PoolMode::Seats,
            &crate::plugin::shape_repr_of(&crate::engine::EngineShape {
                layers: LAYERS,
                ..*streamed.shape()
            }),
            (
                script.limits.seats as u64,
                (script.limits.max_blocks * 16) as u64,
                256,
            ),
            4,
            None,
            None,
            Some(card.info().compute_capability),
            Some(crate::plugin::StreamedCut {
                pool_blocks: pool_blocks.into(),
                resident_blocks: resident_blocks.into(),
                ring_slots,
                part_rows,
                kv_e4m3,
                stage_slots: 0,
                spill_set_blocks: 0,
                lane_bytes: 0,
            }),
            card.info().integrated,
        )
        .expect("a working set")
        .host_held_bytes;
        // the host part beside the store: the ids' block tables and the engine's page-locked buffers
        let beside = crate::plugin::working_set_in_mode(
            tenta_cache::one_budget::PoolMode::Seats,
            &crate::plugin::shape_repr_of(&crate::engine::EngineShape {
                layers: LAYERS,
                ..*streamed.shape()
            }),
            (
                script.limits.seats as u64,
                (script.limits.max_blocks * 16) as u64,
                256,
            ),
            4,
            None,
            None,
            Some(card.info().compute_capability),
            None,
            card.info().integrated,
        )
        .expect("a working set")
        .host_held_bytes;
        assert_eq!(
            streamed.streamed_host_capacity() + beside,
            reported,
            "{name}, {pool}: the registered host bytes and the host part beside the store are the working set's host_held_bytes"
        );
        for (index, step) in script.steps.iter().enumerate() {
            streamed
                .step(&step.rows, step.per_seat)
                .unwrap_or_else(|error| panic!("{name}, {pool}: streamed step {index}: {error:?}"));
            assert_eq!(
                logits_of(&streamed, step),
                expected[index],
                "{name}, {pool}, card {ordinal}: the logits of step {index} ({} rows of {} a seat from position {})",
                step.rows.len(),
                step.per_seat,
                step.rows[0].position
            );
        }
        assert_eq!(
            streamed.streamed_tail_rows() > 0,
            tables_hold_a_tail(script),
            "{name}, {pool}: a seat with a resident block after a host block attends a resident tail in place"
        );
        let part = blocks.len() * arena;
        for layer in 0..image.len() / (2 * part) {
            let (keys, values) = streamed
                .streamed_host(layer, blocks.len())
                .expect("the host store");
            assert_eq!(
                image[layer * 2 * part..layer * 2 * part + part],
                keys[..part],
                "{name}, {pool}, layer {layer}: the keys the host holds"
            );
            assert_eq!(
                image[layer * 2 * part + part..(layer + 1) * 2 * part],
                values[..part],
                "{name}, {pool}, layer {layer}: the values the host holds"
            );
        }
        eprintln!(
            "{name}, {pool}, card {ordinal}: {} steps, {resident_blocks} of {pool_blocks} blocks resident: every row equal",
            script.steps.len()
        );
    }

    #[test]
    #[ignore = "opens card 1 (or the first of TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_streamed_card_answers_the_resident_cards_rows_over_f16_and_e4m3_pools() {
        let Some(cards) = cards_or_skip(1) else {
            return;
        };
        let card = cards[0];
        for script in [
            one_seat_script(),
            over_ring_script(),
            past_the_ring_script(),
            tail_script(160, false),
            tail_script(24, false),
        ] {
            for kv_e4m3 in [false, true] {
                streamed_card_rows_are_resident_rows(card, &script, kv_e4m3);
            }
        }
    }

    /// The DFlash 2 drafter of the 27B, converted from its published files.
    fn drafter_image() -> tenta_serving::dflash::DFlashImage {
        let dir = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
            .join(".cache/tentaforge/drafters/incoai-qwen3.8-27b-dflash2-fp8");
        let config = std::fs::read(dir.join("config.json")).expect("the drafter's config");
        let weights = std::fs::read(dir.join("model.safetensors")).expect("the drafter's weights");
        tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
            .expect("the drafter converts")
    }

    /// The index of the largest logit (the lowest of equal ones).
    fn greedy(logits: &[f32]) -> u32 {
        let mut best = 0;
        for (index, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = index;
            }
        }
        best as u32
    }

    /// One seat drafted by DFlash 2 over the group, its context streamed (16 resident blocks, a ring of 32 slots) or
    /// resident: prompt chunks to 712 positions, then rounds of a draft from the target's last pick, a verify pass of the
    /// pick and the drafts, and the commit of the accepted run, until 1,400 positions (the span past the ring, in parts).
    /// Every round's drafts and every verify row's logits, in order.
    fn drafted_rounds(
        cards: &[Arc<Card>],
        image: &tenta_serving::dflash::DFlashImage,
        streamed: bool,
    ) -> Vec<(Vec<u32>, Vec<Vec<u32>>)> {
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 300,
            max_blocks: 300,
            max_rows: 256,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut group = stream_group(
            cards,
            EngineLimits {
                pool_blocks: if streamed { 16 } else { 300 },
                ..limits
            },
            &[(0..300).collect()],
            true,
        );
        if streamed {
            for rank in &mut group.ranks {
                rank.enable_streaming(300, 32, 256, true)
                    .expect("streaming");
            }
        }
        group
            .attach_dflash(&image.shape, &image.bytes)
            .expect("the drafter attaches");
        group.dflash_start_at(0, 0);
        let mut at = 0;
        let mut last = Vec::new();
        for chunk in [256_u32, 256, 200] {
            group
                .step(&seat_rows(0, at, chunk), chunk as usize)
                .expect("prompt chunk");
            last = group.logits(chunk as usize - 1).expect("logits");
            at += chunk;
        }
        let mut anchor = greedy(&last);
        let mut rounds = Vec::new();
        while at < 1_400 {
            let drafts = group.dflash_draft_one(0, anchor, 7).expect("a draft");
            let tokens: Vec<u32> = std::iter::once(anchor)
                .chain(drafts.iter().copied())
                .collect();
            group
                .verify_step(&[SpeculativeRun {
                    slot: 0,
                    first: at,
                    tokens: tokens.clone(),
                }])
                .expect("a verify pass");
            let rows: Vec<Vec<f32>> = (0..tokens.len())
                .map(|row| group.logits(row).expect("logits"))
                .collect();
            // the run keeps the pick and every draft the target picks after the token before it
            let mut kept = 1;
            while kept < tokens.len() && tokens[kept] == greedy(&rows[kept - 1]) {
                kept += 1;
            }
            if tokens.len() > 1 {
                group.commit_verified(&[(0, kept)]).expect("commit");
            }
            anchor = greedy(&rows[kept - 1]);
            at += kept as u32;
            rounds.push((
                drafts,
                rows.iter()
                    .map(|row| row.iter().map(|v| v.to_bits()).collect())
                    .collect(),
            ));
        }
        rounds
    }

    /// **A drafted seat's rows over a streamed context are the resident run's**: [`drafted_rounds`] streamed and resident
    /// give the same drafts and the same logits of every verify row, round for round.
    fn drafted_rows_are_resident_rows(
        ordinals: &[u32],
        image: &tenta_serving::dflash::DFlashImage,
    ) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let resident = drafted_rounds(&cards, image, false);
        let streamed = drafted_rounds(&cards, image, true);
        assert_eq!(
            resident.len(),
            streamed.len(),
            "cards {ordinals:?}: the rounds"
        );
        for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
            assert_eq!(a.0, b.0, "cards {ordinals:?}: the drafts of round {index}");
            assert_eq!(
                a.1, b.1,
                "cards {ordinals:?}: the verify rows of round {index}"
            );
        }
        let drafted: usize = resident.iter().map(|round| round.0.len()).sum();
        eprintln!(
            "cards {ordinals:?}: {} drafted rounds ({drafted} drafts) over a streamed context: every draft and row equal",
            resident.len()
        );
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID), reads the model and its drafter"]
    fn a_drafted_seat_over_a_streamed_context_answers_the_resident_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        let image = drafter_image();
        drafted_rows_are_resident_rows(&cards[..2], &image);
        if cards.len() > 2 {
            drafted_rows_are_resident_rows(&cards, &image);
        }
    }

    /// **A granted host KV store registers the bytes the working-set word reports, and the effective plan echoes the
    /// take** (plan role `kv-host-store`, ABI 50; ADR-0069 amendment of 2026-11-25, decision 6), on one card's hybrid
    /// engine and on a tensor group of two and of four:
    /// the engine is sealed with a pool of 64 blocks and streamed past it by the seal's own call
    /// ([`crate::plugin::span::stream_past_the_pool`]) under a grant that is no whole number of blocks; the host bytes every
    /// rank registered, summed, are the `host_held_bytes` the working-set word prices for the same grant
    /// ([`crate::plugin::placement::planned_streamed_cut`]), at most the grant; the block ids run on past the pool by the
    /// streamed blocks; the take the seal answers is the registered bytes, under the grant, and the effective plan names
    /// the role REQUIRED with them. **Mutation.** Register the spare block twice, count the resident blocks in the store,
    /// cut the store per rank by its own share or answer the grant as the take: this fails.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_granted_host_store_registers_the_bytes_the_working_set_reports() {
        use crate::plugin::{NvidiaResidentEngine, NvidiaTensorGroup, stream_past_the_pool};
        let granted: u64 = (100 << 20) + 12_345;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 64,
            max_blocks: 300,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let Some(ordinals) = cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let path = test_model();
        let shape = Engine::shape_of(&GgufFile::open(&path).expect("model")).expect("shape");
        let cut_shape = EngineShape {
            layers: LAYERS,
            ..shape
        };
        let mut groups = vec![1, 2];
        if ordinals.len() > 2 {
            groups.push(ordinals.len());
        }
        for ranks in groups {
            let cards: Vec<Arc<Card>> = ordinals[..ranks]
                .iter()
                .map(|&o| driver.open(o).expect("open"))
                .collect();
            let mut engine = if let [card] = &cards[..] {
                let mut file = GgufFile::open(&path).expect("model");
                NvidiaResidentEngine::Card(Box::new(
                    Engine::from_source_in_kv(
                        card,
                        &shape,
                        &mut GgufSource(&mut file),
                        limits,
                        Some(LAYERS),
                        crate::emitter::kernels::recurrence::StateFormat::F32,
                        false,
                    )
                    .expect("engine"),
                ))
            } else {
                NvidiaResidentEngine::Group(Box::new(NvidiaTensorGroup::of_engine(
                    stream_group(&cards, limits, &[], false),
                    cards.clone(),
                    limits,
                )))
            };
            let (slots, rule, taken) =
                stream_past_the_pool(&mut engine, granted, false, false, None)
                    .expect("streamed")
                    .expect("a store taken");
            let registered: u64 = match &engine {
                NvidiaResidentEngine::Card(hybrid) => hybrid.streamed_host_capacity(),
                NvidiaResidentEngine::Group(group) => group
                    .sharded()
                    .ranks
                    .iter()
                    .map(Engine::streamed_host_capacity)
                    .sum(),
                _ => unreachable!("built above"),
            };
            let info = cards[0].info();
            let positions = (limits.max_blocks * 16) as u64;
            let cut = crate::plugin::planned_streamed_cut(
                &crate::plugin::shape_repr_of(&cut_shape),
                granted,
                (limits.seats as u64, positions, 256),
                None,
                (info.total_memory, info.compute_capability),
                false,
                None,
            )
            .expect("a cut");
            let reported = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::Seats,
                &crate::plugin::shape_repr_of(&cut_shape),
                (limits.seats as u64, positions, 256),
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                Some(cut),
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            // the host part beside the store: the ids' block tables and the engine's page-locked buffers
            let beside = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::Seats,
                &crate::plugin::shape_repr_of(&cut_shape),
                (limits.seats as u64, positions, 256),
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                None,
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            assert_eq!(
                registered + beside,
                reported,
                "{ranks} card(s): the registered host bytes and the host part beside the store are the word's host_held_bytes"
            );
            assert!(
                registered > 0 && registered <= granted,
                "{ranks} card(s): within the grant"
            );
            assert_eq!(
                slots as u64, cut.pool_blocks,
                "{ranks} card(s): the store holds the streamed blocks"
            );
            assert_eq!(
                rule.keep,
                256 / 16 + 1,
                "{ranks} card(s): a step's blocks stay on the card"
            );
            assert_eq!(
                taken, registered,
                "{ranks} card(s): the take is the registered bytes, not the grant"
            );
            let echo = crate::plugin::effective(
                crate::emitter::kernels::recurrence::StateFormat::F32,
                false,
                0,
                false,
                (false, Some(taken), None),
                None,
                None,
                None,
                None,
                crate::plugin::PromptPassAnswer {
                    pass: 256,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .into_iter()
            .find(|entry| entry.role == tenta_device::plugin::repr::precision_role::KV_HOST_STORE)
            .expect("the role's echo");
            assert_eq!(
                (echo.requirement, echo.parameters[0]),
                (
                    tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED,
                    taken
                ),
                "{ranks} card(s): the effective plan echoes the take"
            );
            eprintln!(
                "{ranks} card(s): {granted} bytes granted, {registered} registered and reported, {} blocks streamed past 64",
                cut.pool_blocks
            );
        }
    }

    /// The engines a spill test steps: one card's (its pool the one-budget maps) or a tensor group's.
    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum SpillRunner {
        Card(Box<Engine>),
        Group(TensorGroup<Engine>),
    }

    impl SpillRunner {
        /// The first [`LAYERS`] layers on `cards` at `limits`, one card's pool under the one-budget mode.
        fn load(cards: &[Arc<Card>], limits: EngineLimits) -> Self {
            if let [card] = cards {
                let path = test_model();
                let mut file = GgufFile::open(&path).expect("model");
                let shape = Engine::shape_of(&file).expect("shape");
                return Self::Card(Box::new(
                    Engine::from_source_in_kv_budget(
                        card,
                        &shape,
                        &mut GgufSource(&mut file),
                        limits,
                        Some(LAYERS),
                        crate::emitter::kernels::recurrence::StateFormat::F32,
                        false,
                        true,
                    )
                    .expect("engine"),
                ));
            }
            Self::Group(stream_group(cards, limits, &[], false))
        }

        fn engines(&self) -> Vec<&Engine> {
            match self {
                Self::Card(engine) => vec![&**engine],
                Self::Group(group) => group.ranks.iter().collect(),
            }
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) {
            match self {
                Self::Card(engine) => engine.set_table_row(slot, row),
                Self::Group(group) => group.set_table_row(slot, row),
            }
            .expect("table row");
        }

        fn enable_streaming(&mut self, total: usize, ring: u32, part_rows: u32) {
            match self {
                Self::Card(engine) => engine.enable_streaming(total, ring, part_rows, true),
                Self::Group(group) => group.enable_streaming(total, ring, part_rows),
            }
            .expect("streaming");
        }

        fn spill(&mut self, moves: &[(u32, u32)]) {
            match self {
                Self::Card(engine) => engine.spill_blocks(moves),
                Self::Group(group) => group.spill_blocks(moves),
            }
            .expect("a spill");
        }

        fn step(&mut self, rows: &[StepRow], per_seat: usize) {
            match self {
                Self::Card(engine) => engine.step(rows, per_seat),
                Self::Group(group) => group.step(rows, per_seat),
            }
            .expect("a step");
        }

        fn logits(&self, row: usize) -> Vec<u32> {
            match self {
                Self::Card(engine) => engine.logits(row),
                Self::Group(group) => group.logits(row),
            }
            .expect("logits")
            .iter()
            .map(|value| value.to_bits())
            .collect()
        }
    }

    /// Two seats' prompts of 256 tokens, then decode steps of both seats together to 1,200 positions each, through
    /// [`crate::plugin::NvidiaSeatPool`] as the plugin's `prepare` maps them (the step's first written block `before`,
    /// [`crate::plugin::NvidiaSeatPool::map_spilling`], the spilled blocks copied by the engine before the step), over
    /// `pool` blocks on the card and, with `store`, that many store slots; every step's logits of every seat, and how many
    /// blocks each step spilled.
    fn spilled_rounds(
        cards: &[Arc<Card>],
        pool: usize,
        store: Option<usize>,
    ) -> (Vec<Vec<Vec<u32>>>, Vec<usize>) {
        const WINDOW_BLOCKS: usize = 80;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: pool,
            max_blocks: WINDOW_BLOCKS,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut runner = SpillRunner::load(cards, limits);
        if let SpillRunner::Card(engine) = &mut runner {
            for seat in 0..2 {
                engine.acquire_state_page(seat).expect("a state page");
            }
        }
        let mut seats = crate::plugin::NvidiaSeatPool::new(2, WINDOW_BLOCKS * 16, pool, 1)
            .expect("a seat pool");
        if let Some(slots) = store {
            seats
                .add_store(
                    slots,
                    crate::plugin::SpillRule {
                        keep: 17,
                        quantum: 16,
                    },
                )
                .expect("a store");
            runner.enable_streaming(pool + slots, 32, 256);
        }
        for seat in 0..2 {
            assert_eq!(
                seats.reserve(seat, WINDOW_BLOCKS * 16).expect("asked"),
                None
            );
        }
        let token = |seat: usize, position: usize| {
            1_000 + ((seat * 7_919 + position * 104_729) % 30_000) as u32
        };
        let mut rounds = Vec::new();
        let mut spilled = Vec::new();
        let mut take = |runner: &mut SpillRunner,
                        seats: &mut crate::plugin::NvidiaSeatPool,
                        rows: &[StepRow],
                        per_seat: usize| {
            let mut moved = 0;
            for seat_rows in rows.chunks(per_seat) {
                let seat = seat_rows[0].slot as usize;
                let first = seat_rows[0].position as usize;
                let reach = first + seat_rows.len();
                let crate::plugin::MapSpilled {
                    row,
                    moves,
                    rows: others,
                } = seats
                    .map_spilling(seat, reach, first / 16)
                    .expect("a mapping");
                if !moves.is_empty() {
                    let pairs: Vec<(u32, u32)> = moves.iter().map(|m| (m.card, m.store)).collect();
                    runner.spill(&pairs);
                    moved += pairs.len();
                }
                for (other, other_row) in &others {
                    runner.set_table_row(*other, other_row);
                }
                runner.set_table_row(seat, &row);
                seats.set_held(seat, reach);
            }
            runner.step(rows, per_seat);
            rounds.push(
                (0..rows.len() / per_seat)
                    .map(|seat| runner.logits(seat * per_seat + per_seat - 1))
                    .collect(),
            );
            spilled.push(moved);
        };
        for seat in 0..2_u32 {
            let rows: Vec<StepRow> = (0..256)
                .map(|position| StepRow {
                    slot: seat,
                    token: token(seat as usize, position),
                    position: position as u32,
                })
                .collect();
            take(&mut runner, &mut seats, &rows, 256);
        }
        for position in 256..1_200 {
            let rows: Vec<StepRow> = (0..2_u32)
                .map(|seat| StepRow {
                    slot: seat,
                    token: token(seat as usize, position),
                    position: position as u32,
                })
                .collect();
            take(&mut runner, &mut seats, &rows, 1);
        }
        let _ = runner.engines();
        (rounds, spilled)
    }

    /// **A seat that spills its own oldest blocks into the host store answers the resident run's rows** (the ring design
    /// note's 17.3, on one card under the one-budget pool's maps and on a tensor group of two and of four): two seats
    /// grow to 1,200 positions (75 blocks each) over 96 card blocks and a store of 80 slots, so the card runs dry and each
    /// seat spills its oldest blocks a split at a time while the other's stay; every step's logits of both seats equal the
    /// run with every block on the card bit for bit. **Mutation.** Copy a spilled block's keys only, let a spill take the
    /// block a step writes, or skip the copy: this fails.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_seat_that_spills_its_oldest_blocks_answers_the_resident_rows() {
        let Some(ordinals) = cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let mut groups = vec![1, 2];
        if ordinals.len() > 2 {
            groups.push(ordinals.len());
        }
        for ranks in groups {
            let cards: Vec<Arc<Card>> = ordinals[..ranks]
                .iter()
                .map(|&o| driver.open(o).expect("open"))
                .collect();
            let (resident, none) = spilled_rounds(&cards, 160, None);
            assert!(none.iter().all(|moved| *moved == 0));
            let (streamed, moved) = spilled_rounds(&cards, 96, Some(80));
            let total: usize = moved.iter().sum();
            assert!(
                total > 0,
                "{ranks} card(s): the card ran dry and seats spilled"
            );
            for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
                assert_eq!(a, b, "{ranks} card(s): the logits of step {index}");
            }
            eprintln!(
                "{ranks} card(s): {} steps, {total} blocks spilled in {} spills over 96 card blocks: every row equal",
                streamed.len(),
                moved.iter().filter(|moved| **moved > 0).count()
            );
        }
    }

    /// The whole model on `cards` at `limits`: a tensor group of them, or one card's engine.
    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum Runner {
        Group(TensorGroup<Engine>),
        Card(Box<Engine>),
    }

    impl Runner {
        fn load(cards: &[Arc<Card>], limits: EngineLimits) -> Self {
            let path = test_model();
            if let [card] = cards {
                let mut file = GgufFile::open(&path).expect("model");
                let shape = Engine::shape_of(&file).expect("shape");
                return Self::Card(Box::new(
                    Engine::from_source_in_kv(
                        card,
                        &shape,
                        &mut GgufSource(&mut file),
                        limits,
                        None,
                        crate::emitter::kernels::recurrence::StateFormat::F32,
                        false,
                    )
                    .expect("engine"),
                ));
            }
            let shape = Engine::shape_of(&GgufFile::open(&path).expect("model")).expect("shape");
            let exchanges = exchange::flag_group_with(
                cards,
                exchange_capacity(&shape, &limits),
                5_000_000_000,
                None,
                exchange::variant(cards.len()),
                exchange::ExchangeWire::Bf16,
            )
            .expect("exchanges");
            Self::Group(
                TensorGroup::<Engine>::load_over(cards, &path, shape, limits, None, exchanges)
                    .expect("group"),
            )
        }

        fn engines(&self) -> Vec<&Engine> {
            match self {
                Self::Group(group) => group.ranks.iter().collect(),
                Self::Card(engine) => vec![&**engine],
            }
        }

        fn engines_mut(&mut self) -> Vec<&mut Engine> {
            match self {
                Self::Group(group) => group.ranks.iter_mut().collect(),
                Self::Card(engine) => vec![&mut **engine],
            }
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) {
            match self {
                Self::Group(group) => group.set_table_row(slot, row),
                Self::Card(engine) => engine.set_table_row(slot, row),
            }
            .expect("table row");
        }

        fn step(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) {
            match (self, headless) {
                (Self::Group(group), false) => group.step(rows, per_seat),
                (Self::Group(group), true) => group.step_headless(rows, per_seat),
                (Self::Card(engine), false) => engine.step(rows, per_seat),
                (Self::Card(engine), true) => engine.step_headless(rows, per_seat),
            }
            .expect("a step");
        }

        fn logits(&self, row: usize) -> Vec<f32> {
            match self {
                Self::Group(group) => group.logits(row),
                Self::Card(engine) => engine.logits(row),
            }
            .expect("logits")
        }

        fn group(&mut self) -> &mut TensorGroup<Engine> {
            match self {
                Self::Group(group) => group,
                Self::Card(_) => panic!("a drafted cell runs on a tensor group"),
            }
        }

        /// The copy stream's copying time (the slowest engine's) and bytes (every engine's) since the last read.
        fn copies(&self) -> (f64, u64) {
            self.engines()
                .iter()
                .map(|engine| engine.streamed_copy_time().expect("copy time"))
                .fold((0.0, 0), |(ms, bytes), (m, b)| (f64::max(ms, m), bytes + b))
        }
    }

    /// The bytes of card memory a streamed cell keeps free beside the pool: the step's own allocations past the load and
    /// the driver's.
    const STREAM_MARGIN_BYTES: u64 = 1 << 30;

    /// **DIAGNOSTIC: one long-context cell of the whole model**, every number a diagnostic (no HTTP, no packed passes),
    /// for the measure of streaming at scale. The cell is `TENTA_NVIDIA_STREAM_CELL` =
    /// `<name> <prompt ids file> <answer tokens> <seats> <chunk rows> <cards> <ring slots> <resident blocks> <drafts>`.
    ///
    /// Each of `seats` seats holds the prompt and its answer; `cards` is 1 (the first test card) or 2 (a tensor pair).
    /// `resident blocks` other than 0 forces that pool and streams the rest. `drafts` other than 0 decodes one seat on
    /// a group by rounds of the DFlash 2 drafter: a draft of up to that many proposals after the target's last pick, one
    /// verify pass of the pick and the drafts, the commit of the run the target keeps.
    /// **The resident part is every block the card holds**: the model is loaded once with a pool of one block to read the
    /// card's room, and the pool is then cut to every block that room holds beside the streamed part's own bytes and
    /// [`STREAM_MARGIN_BYTES`]. A cell whose blocks all fit runs resident, and any other cell streams the blocks past
    /// that pool. The JSON line appended to `TENTA_NVIDIA_STREAM_OUT` holds:
    /// - the blocks resident and streamed;
    /// - the prefill time, every prompt chunk's and decode step's time;
    /// - the copy stream's copying time and bytes;
    /// - every seat's answer.
    #[test]
    #[ignore = "a diagnostic cell: opens test cards, reads the whole model and TENTA_NVIDIA_STREAM_CELL"]
    #[allow(clippy::too_many_lines)]
    fn diagnostic_long_context_cell() {
        let Some(test_ordinals) = cards_or_skip(1) else {
            return;
        };
        let Ok(cell) = std::env::var("TENTA_NVIDIA_STREAM_CELL") else {
            skipped!("names no cell (TENTA_NVIDIA_STREAM_CELL)");
            return;
        };
        let out = std::env::var("TENTA_NVIDIA_STREAM_OUT").expect("TENTA_NVIDIA_STREAM_OUT");
        let words: Vec<&str> = cell.split_whitespace().collect();
        let [
            name,
            prompt_file,
            answer,
            seats,
            chunk_rows,
            card_count,
            ring_slots,
            forced,
            drafts,
        ] = words[..]
        else {
            panic!(
                "a cell is: name, prompt ids file, answer tokens, seats, chunk rows, cards, ring slots, \
                 resident blocks, drafts"
            );
        };
        let prompt: Vec<u32> = std::fs::read_to_string(prompt_file)
            .expect("the prompt")
            .split_whitespace()
            .map(|id| id.parse().expect("a token id"))
            .collect();
        let parse = |word: &str| -> usize { word.parse().expect("a number") };
        let (answer, seats, chunk_rows, card_count, ring_slots, forced, drafts) = (
            parse(answer) as u32,
            parse(seats),
            parse(chunk_rows),
            parse(card_count),
            parse(ring_slots) as u32,
            parse(forced),
            parse(drafts),
        );
        assert!(
            drafts == 0 || (seats == 1 && card_count > 1),
            "a drafted cell is one seat on a group"
        );
        let seat_blocks = (prompt.len() + answer as usize).div_ceil(16) + 1;
        let total = seats * seat_blocks;
        let limits = EngineLimits {
            seats,
            pool_blocks: total,
            max_blocks: seat_blocks,
            max_rows: chunk_rows.max(seats),
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let driver = Driver::load().expect("libcuda loads");
        assert!(
            card_count <= test_ordinals.len(),
            "the cell names {card_count} cards and {} test cards are here",
            test_ordinals.len()
        );
        let cards: Vec<Arc<Card>> = test_ordinals[..card_count]
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        // the card's room beside the model at a pool of one block, and the blocks of every attention layer it holds
        let loaded = Instant::now();
        let (room, block_bytes, streamed_bytes) = {
            let probe = Runner::load(
                &cards,
                EngineLimits {
                    pool_blocks: 1,
                    ..limits
                },
            );
            let engine = probe.engines()[0];
            let room = cards
                .iter()
                .map(|card| card.free_memory().expect("free"))
                .min()
                .expect("a card");
            let block =
                engine.pool_block_bytes_per_layer() * engine.shape().attention_layers() as u64;
            let streamed = crate::engine::streamed_device_bytes(
                engine.shape(),
                &limits,
                (crate::engine::target_of(&cards[0]).expect("target"), false),
                (ring_slots, 256),
            );
            (room, block, streamed)
        };
        let fits = usize::try_from(room.saturating_sub(STREAM_MARGIN_BYTES) / block_bytes)
            .expect("blocks");
        let streamed = forced > 0 || fits < total;
        let resident_blocks = if forced > 0 {
            forced
        } else if streamed {
            usize::try_from(room.saturating_sub(STREAM_MARGIN_BYTES + streamed_bytes) / block_bytes)
                .expect("blocks")
        } else {
            total
        };
        let mut runner = Runner::load(
            &cards,
            EngineLimits {
                pool_blocks: resident_blocks,
                ..limits
            },
        );
        if streamed {
            for engine in runner.engines_mut() {
                engine
                    .enable_streaming(total, ring_slots, 256, true)
                    .expect("streaming");
                engine.time_streamed_copies(true);
            }
        }
        for seat in 0..seats {
            let first = (seat * seat_blocks) as u32;
            runner.set_table_row(
                seat,
                &(first..first + seat_blocks as u32).collect::<Vec<u32>>(),
            );
        }
        if drafts > 0 {
            let image = drafter_image();
            let group = runner.group();
            group.enable_verify(1).expect("verify");
            group
                .attach_dflash(&image.shape, &image.bytes)
                .expect("the drafter attaches");
            group.dflash_start_at(0, 0);
        }
        let load_s = loaded.elapsed().as_secs_f64();
        // every seat's prompt in chunks of `chunk_rows` rows, the last one deciding
        let started = Instant::now();
        let (mut chunk_ms, mut chunk_copy) = (Vec::new(), Vec::new());
        let mut answers: Vec<Vec<u32>> = Vec::new();
        for seat in 0..seats {
            let mut at = 0;
            for chunk in prompt.chunks(chunk_rows) {
                let rows: Vec<StepRow> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, token)| StepRow {
                        slot: seat as u32,
                        token: *token,
                        position: at + i as u32,
                    })
                    .collect();
                let chunk_started = Instant::now();
                let last = at as usize + chunk.len() == prompt.len();
                runner.step(&rows, rows.len(), !last);
                if last {
                    answers.push(vec![greedy(&runner.logits(rows.len() - 1))]);
                }
                chunk_ms.push(chunk_started.elapsed().as_secs_f64() * 1e3);
                chunk_copy.push(runner.copies());
                at += chunk.len() as u32;
            }
        }
        let prefill_s = started.elapsed().as_secs_f64();
        // every seat's answer, one decode step of every seat at a time, or one drafted round at a time
        let (mut step_ms, mut step_copy, mut kept_runs) = (Vec::new(), Vec::new(), Vec::new());
        let mut at = prompt.len() as u32;
        while drafts > 0 && (answers[0].len() as u32) < answer {
            let anchor = *answers[0].last().expect("a token");
            let round_started = Instant::now();
            let group = runner.group();
            let proposals = group.dflash_draft_one(0, anchor, drafts).expect("a draft");
            let tokens: Vec<u32> = std::iter::once(anchor).chain(proposals).collect();
            group
                .verify_step(&[SpeculativeRun {
                    slot: 0,
                    first: at,
                    tokens: tokens.clone(),
                }])
                .expect("a verify pass");
            let picks: Vec<u32> = (0..tokens.len())
                .map(|row| greedy(&group.logits(row).expect("logits")))
                .collect();
            // the run keeps the pick and every draft the target picks after the token before it
            let mut kept = 1;
            while kept < tokens.len() && tokens[kept] == picks[kept - 1] {
                kept += 1;
            }
            if tokens.len() > 1 {
                group.commit_verified(&[(0, kept)]).expect("commit");
            }
            answers[0].extend(&tokens[1..kept]);
            answers[0].push(picks[kept - 1]);
            at += kept as u32;
            step_ms.push(round_started.elapsed().as_secs_f64() * 1e3);
            step_copy.push(runner.copies());
            kept_runs.push(kept);
        }
        answers[0].truncate(answer.max(1) as usize);
        for step in (1..answer).filter(|_| drafts == 0) {
            let rows: Vec<StepRow> = (0..seats)
                .map(|seat| StepRow {
                    slot: seat as u32,
                    token: *answers[seat].last().expect("a token"),
                    position: prompt.len() as u32 + step - 1,
                })
                .collect();
            let step_started = Instant::now();
            runner.step(&rows, 1, false);
            for (seat, tokens) in answers.iter_mut().enumerate() {
                tokens.push(greedy(&runner.logits(seat)));
            }
            step_ms.push(step_started.elapsed().as_secs_f64() * 1e3);
            step_copy.push(runner.copies());
        }
        let list = |values: &[f64]| {
            values
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let bytes = |values: &[(f64, u64)]| {
            values
                .iter()
                .map(|c| c.1.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let answers_json = answers
            .iter()
            .map(|tokens| {
                format!(
                    "[{}]",
                    tokens
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let line = format!(
            "{{\"cell\":\"{name}\",\"cards\":{card_count},\"seats\":{seats},\"chunk_rows\":{chunk_rows},\
             \"prompt\":{},\"blocks\":{total},\"room_bytes\":{room},\"block_bytes\":{block_bytes},\
             \"resident_blocks\":{resident_blocks},\"streamed_blocks\":{},\"streamed\":{streamed},\
             \"ring_slots\":{ring_slots},\"load_s\":{load_s:.1},\"prefill_s\":{prefill_s:.3},\
             \"prefill_tok_s\":{:.1},\"chunk_ms\":[{}],\"chunk_copy_ms\":[{}],\"chunk_copy_bytes\":[{}],\
             \"step_ms\":[{}],\"step_copy_ms\":[{}],\"step_copy_bytes\":[{}],\"drafts\":{drafts},\"kept\":[{}],\
             \"answers\":[{answers_json}]}}\n",
            prompt.len(),
            total - resident_blocks,
            (seats * prompt.len()) as f64 / prefill_s,
            list(&chunk_ms),
            list(&chunk_copy.iter().map(|c| c.0).collect::<Vec<_>>()),
            bytes(&chunk_copy),
            list(&step_ms),
            list(&step_copy.iter().map(|c| c.0).collect::<Vec<_>>()),
            bytes(&step_copy),
            kept_runs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
        use std::io::Write;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&out)
            .expect("the output")
            .write_all(line.as_bytes())
            .expect("write");
        eprintln!(
            "DIAGNOSTIC {name}: {seats} x {} positions on {card_count} card(s): {resident_blocks} of {total} blocks \
             resident, {} streamed; prefill {prefill_s:.1} s ({:.1} tok/s), decode {:.2} ms a step of {seats} rows",
            prompt.len(),
            total - resident_blocks,
            (seats * prompt.len()) as f64 / prefill_s,
            step_ms.iter().sum::<f64>() / step_ms.len() as f64
        );
    }

    /// One seat's prompt of 4,608 positions in chunks of `width` rows, then 64 decode steps, over the 300-block slice
    /// (resident, or streamed with 16 resident blocks and a ring holding the span): the logits at every 512th position
    /// (the end of a chunk at both widths), every decode step's logits, and the host store or the pools past the prefix.
    fn chunked_rows(
        cards: &[Arc<Card>],
        width: u32,
        streamed: bool,
    ) -> (Vec<Vec<u32>>, Vec<Vec<u8>>) {
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 300,
            max_blocks: 300,
            max_rows: 512,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut group = stream_group(
            cards,
            EngineLimits {
                pool_blocks: if streamed { 16 } else { 300 },
                ..limits
            },
            &[(0..300).collect()],
            false,
        );
        if streamed {
            for rank in &mut group.ranks {
                rank.enable_streaming(300, 300, 512, true)
                    .expect("streaming");
            }
        }
        let bits = |logits: Vec<f32>| logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let mut answered = Vec::new();
        let mut at = 0;
        while at < 4_608 {
            group
                .step(&seat_rows(0, at, width), width as usize)
                .expect("prompt chunk");
            at += width;
            if at.is_multiple_of(512) {
                answered.push(bits(group.logits(width as usize - 1).expect("logits")));
            }
        }
        for _ in 0..64 {
            group.step(&seat_rows(0, at, 1), 1).expect("decode step");
            answered.push(bits(group.logits(0).expect("logits")));
            at += 1;
        }
        let blocks: Vec<u32> = (16..300).collect();
        let held = group
            .ranks
            .iter()
            .map(|rank| {
                if streamed {
                    let mut image = Vec::new();
                    // the slice's two attention layers
                    for layer in 0..2 {
                        let (keys, values) = rank
                            .streamed_host(layer, blocks.len())
                            .expect("the host store");
                        let part = blocks.len() * (rank.pool_block_bytes_per_layer() / 2) as usize;
                        image.extend_from_slice(&keys[..part]);
                        image.extend_from_slice(&values[..part]);
                    }
                    image
                } else {
                    let mut image = vec![
                        0_u8;
                        usize::try_from(rank.kv_image_bytes(blocks.len()))
                            .expect("image")
                    ];
                    rank.export_blocks(&blocks, 0, &mut image).expect("export");
                    image
                }
            })
            .collect();
        (answered, held)
    }

    /// **A row's bits do not depend on the width of the prompt chunk it sits in, resident or streamed**: one seat's prompt
    /// in chunks of 256 and of 512 rows, resident, and in chunks of 512 rows streamed, give the same logits at every 512th
    /// position, the same decode steps after, and the same keys and values past the prefix.
    fn wider_chunks_answer_the_same_rows(ordinals: &[u32]) {
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let narrow = chunked_rows(&cards, 256, false);
        let wide = chunked_rows(&cards, 512, false);
        let streamed = chunked_rows(&cards, 512, true);
        assert_eq!(
            narrow.0, wide.0,
            "cards {ordinals:?}: resident rows of chunks of 256 and 512"
        );
        assert_eq!(
            narrow.1, wide.1,
            "cards {ordinals:?}: resident keys and values of chunks of 256 and 512"
        );
        assert_eq!(
            wide.0, streamed.0,
            "cards {ordinals:?}: rows of chunks of 512, resident and streamed"
        );
        assert_eq!(
            wide.1, streamed.1,
            "cards {ordinals:?}: keys and values of chunks of 512, resident and streamed"
        );
        eprintln!(
            "cards {ordinals:?}: {} rows equal over chunks of 256 and 512, resident and streamed",
            narrow.0.len()
        );
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_rows_bits_do_not_depend_on_its_chunk_width_resident_or_streamed() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        wider_chunks_answer_the_same_rows(&cards[..2]);
        if cards.len() > 2 {
            wider_chunks_answer_the_same_rows(&cards);
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the model"]
    fn a_streamed_context_answers_the_resident_contexts_rows() {
        let Some(cards) = cards_or_skip(2) else {
            return;
        };
        for script in [one_seat_script(), doubling_script()] {
            streamed_rows_are_resident_rows(&cards[..2], &script);
            if cards.len() > 2 {
                streamed_rows_are_resident_rows(&cards, &script);
            }
        }
    }
}

#[cfg(test)]
mod fence_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A rank of no card: its call answers what the test sets, its exchange's record is the test's, and it counts its
    /// drains.
    struct HostRank {
        name: String,
        record: Option<StopRecord>,
        drains: Arc<AtomicUsize>,
    }

    impl GroupRank for HostRank {
        type Passes = ();

        fn rank_name(&self) -> String {
            self.name.clone()
        }

        fn drain(&self) -> R<()> {
            self.drains.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn exchange_record(&self) -> Option<R<StopRecord>> {
            self.record.map(Ok)
        }
    }

    fn host_group(records: [Option<StopRecord>; 2]) -> (TensorGroup<HostRank>, Arc<AtomicUsize>) {
        let drains = Arc::new(AtomicUsize::new(0));
        let ranks = records
            .into_iter()
            .enumerate()
            .map(|(rank, record)| {
                (
                    HostRank {
                        name: format!("card-{rank}"),
                        record,
                        drains: Arc::clone(&drains),
                    },
                    0,
                )
            })
            .collect();
        let shape = EngineShape::of_dense(&crate::dense::DenseShape {
            layers: 1,
            hidden: 64,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 32,
            rope_base: 1.0e4,
            eps: 1.0e-6,
            feed_forward: 128,
            vocabulary: 16,
        });
        (
            TensorGroup::of(shape, ranks, exchange::ExchangeWire::F32),
            drains,
        )
    }

    /// **A rank that fails alone fences the group by name, and every later call is refused with the same words**: the
    /// group's ranks are drained, the fence names the failed rank, its error and every rank's card, a group call after
    /// it runs no rank, and [`TensorGroup::fenced`] answers the words. Every rank failing alike over a whole exchange
    /// (each record running at one epoch) is a refusal of the call's arguments and fences nothing. The dense group's
    /// steps run through this rule ([`dense_group`]). **Mutation.** Answer the first failure without the fence, or fence
    /// the alike refusal: this fails.
    #[test]
    fn a_rank_that_fails_alone_fences_the_group_and_an_alike_refusal_does_not() {
        let (mut group, drains) = host_group([None, None]);
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let refused = group
            .together(move |rank: &mut HostRank| {
                counted.fetch_add(1, Ordering::Relaxed);
                if rank.name == "card-1" {
                    Err(EngineError("the card refused a launch".into()))
                } else {
                    Ok(())
                }
            })
            .expect_err("one rank failed");
        assert!(
            refused.0.starts_with("tensor group fenced: rank 1 failed"),
            "{}",
            refused.0
        );
        assert!(
            refused.0.contains("the card refused a launch"),
            "{}",
            refused.0
        );
        assert!(
            refused.0.contains("rank 0 on card-0, rank 1 on card-1"),
            "{}",
            refused.0
        );
        assert_eq!(drains.load(Ordering::Relaxed), 2, "every rank is drained");
        assert_eq!(group.fenced().as_deref(), Some(refused.0.as_str()));
        let counted = Arc::clone(&calls);
        let again = group
            .together(move |_: &mut HostRank| {
                counted.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .expect_err("a fenced group runs nothing");
        assert_eq!(again.0, refused.0);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "no rank ran after the fence"
        );

        let running = Some(exchange::StopRecord::running(7));
        let (mut group, _) = host_group([running, running]);
        let refused = group
            .together(|_: &mut HostRank| -> R<()> {
                Err(EngineError("a row past the seats".into()))
            })
            .expect_err("every rank refused alike");
        assert_eq!(refused.0, "a row past the seats");
        assert_eq!(
            group.fenced(),
            None,
            "an alike refusal over a whole exchange fences nothing"
        );
        group
            .together(|_: &mut HostRank| Ok(()))
            .expect("the group still runs");
    }
}

#[cfg(test)]
mod all_or_none_tests {
    use super::all_or_none;

    /// **A tensor group's per-rank write is every rank's or none's** (the "nothing taken" rule; the 4090's leak (2) of
    /// 2026-11-16, `TensorGroup::<Engine>::set_table_row`): a rank that refuses leaves the ranks before it undone, in reverse
    /// order, and the ranks after it untouched; all succeed, none is undone. **Mutation.** Return on the failure without
    /// the undo, or undo the failed rank too: this fails.
    #[test]
    fn a_refused_rank_leaves_the_ranks_before_it_undone() {
        let mut ranks = vec![0_u32; 4];
        let mut undone = Vec::new();
        let refused = all_or_none(
            &mut ranks,
            |rank| {
                *rank = 1;
                Ok::<(), ()>(())
            },
            |_, _| unreachable!("nothing failed"),
        );
        assert_eq!(refused, Ok(()));
        assert_eq!(ranks, [1, 1, 1, 1]);
        let mut ranks = vec![0_u32; 4];
        let mut seen = 0;
        let refused = all_or_none(
            &mut ranks,
            |rank| {
                seen += 1;
                if seen == 3 {
                    return Err("rank 2 refused");
                }
                *rank = 7;
                Ok(())
            },
            |rank, index| {
                *rank = 0;
                undone.push(index);
            },
        );
        assert_eq!(refused, Err("rank 2 refused"));
        assert_eq!(
            ranks,
            [0, 0, 0, 0],
            "the ranks before the refusal were put back"
        );
        assert_eq!(undone, [1, 0], "in reverse order");
    }
}
