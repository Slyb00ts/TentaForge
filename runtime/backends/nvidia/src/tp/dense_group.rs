// =============================================================================
// File: dense_group.rs
// Description: A tensor group of the dense llama engine (`TensorGroup<DenseEngine>`): each rank a `DenseEngine` over
//              its pieces of the shared residency rule's cut (`dense_shard`), every layer meeting its peers at the
//              exchange, rank zero answering the logits.
// Example: let mut group = TensorGroup::<DenseEngine>::load(&cards, path, limits, None, None)?;
//          group.step(&rows, 1)?; let logits = group.logits(0)?;
// =============================================================================

//! **What a rank computes.** Rank `r` of `N` holds the key heads the residency rule gives it and the query heads that
//! read them, its rows of `ffn_gate` and `ffn_up` and its columns of `ffn_down` ([`super::dense_shard`]). Each layer:
//!
//! - the attention over its own heads, its rows quantised over its own columns as the output projection reads them;
//! - on a pair the rule keeps `attn_output` whole, so the ranks gather each other's attended columns (codes, scales and
//!   sums, 1.25 bytes an element; `Exchange::gather_columns`) and both run the whole projection, whose bits are one
//!   card's; past a pair each runs its columns' share and the partial sums are all-reduced;
//! - the feed-forward over its own units, `ffn_down`'s partial sums all-reduced by the rank tree.
//!
//! Every rank so holds the whole residual stream and runs the output norm and the head; the group answers rank zero's
//! logits, and a chained step's picks once every rank picked the same on its own card. A row's bits
//! are a function of the row alone (each kernel's and the exchange's order is the row's own), so a row answers the same
//! bits alone and in any batch; they are the group's own, not one card's (the down projection's sum crosses the
//! wire), and are held to goldens of their own per architecture, group size and wire.
//!
//! **Gemma 4's DFlash drafter is split over the ranks** as vLLM 0.34 shards a drafter under tensor parallelism (the
//! target's group, `DFlashQwen3Attention` over `QKVParallelLinear` and `RowParallelLinear`, its context keys and values
//! the rank's own key heads): each rank holds its query heads, the key heads they read and their contexts and rings, its
//! steps of the feed-forward, and the context projection whole; a draft pass's output and down products are added over
//! the ranks by the group's exchange, and rank zero runs the head ([`TensorGroup::layered_draft`]).
//!
//! **What the group does not carry.** No one-byte-budget pool (the pools, and the drafter's contexts, are
//! whole at the cut, the counted road of the hybrid group) and no seat image. A decode step may be left on the cards and greedy steps
//! chained (ABI 44 group 41): the ranks meet at their exchanges on the cards, with no host turn between two steps.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_WEIGHTS, ExecutionManifest, ManifestTensorDescriptor,
    ResidentMetadataSource,
};
use tenta_tensor_parallel::residency::{ShapeFacts, ShardEngine, ShardModel};

use super::dense_shard::{DenseCut, DenseShardSource};
use super::{StopRecord, TensorGroup, exchange, exchange_capacity, fail};
use crate::dense::{DenseEngine, DenseRankPlace, DenseShape};
use crate::driver::Card;
use crate::engine::{
    CardStepFlight, EngineError, EngineLimits, EngineShape, GgufSource, StepRow, WeightSource,
};
use crate::loader::{GGML_F32, GGML_Q4_K, GGML_Q6_K, GgufFile};

type R<T> = Result<T, EngineError>;

/// **What the ranks of a dense group read their pieces from**: the residency rule's model of the manifest, the records
/// of the sealed arena (sorted by name) and a reader of the weights span.
pub(crate) struct DenseWeights<'a> {
    pub model: &'a ShardModel,
    pub records: &'a [ResidentMetadataSource],
    /// Reads bytes at an offset of the weights span.
    pub read: &'a dyn Fn(u64, &mut [u8]) -> R<()>,
}

/// **The device bytes one rank of a dense group holds for its exchange** at `limits`: its areas. The dense engine's decode
/// graphs are priced by no working set, a rank's or one card's.
pub(crate) fn dense_exchange_bytes(
    shape: &EngineShape,
    limits: &EngineLimits,
    ranks: usize,
) -> u64 {
    exchange::rank_bytes(exchange_capacity(shape, limits), ranks)
}

/// **The residency rule's figures of a dense shape**: one kind of attention layer, no recurrence.
pub(crate) const fn dense_facts(shape: &DenseShape) -> ShapeFacts {
    ShapeFacts {
        engine: ShardEngine::Dense,
        layers: shape.layers,
        query_heads: shape.q_heads as usize,
        kv_heads: shape.kv_heads as usize,
        head_dim: shape.head_dim as usize,
        recurrence: None,
        layer_kinds: None,
    }
}

/// **Whether the ranks answered one word apart**, named, or `None` where they answered alike: every rank the same answer,
/// or every rank the same refusal. A rank that refused beside one that answered is apart, as are two answers or two
/// refusals that differ: the ranks' own copies of shared bookkeeping (a draft's plan, a verify's commits) no longer stand
/// alike.
fn ranks_apart<T: PartialEq>(answers: &[R<T>]) -> Option<String> {
    let first = answers.first()?;
    let rank = answers.iter().position(|answer| answer != first)?;
    let said = |answer: &R<T>| match answer {
        Ok(_) => "answered".to_owned(),
        Err(error) => format!("refused: {}", error.0),
    };
    Some(format!(
        "rank 0 {}, rank {rank} {}",
        said(first),
        said(&answers[rank])
    ))
}

/// Every rank keeps its old drafter and graphs until the last preparation succeeds.
fn install_together<F: FnOnce()>(prepared: impl Iterator<Item = R<F>>) -> R<()> {
    for install in prepared.collect::<R<Vec<_>>>()? {
        install();
    }
    Ok(())
}

impl TensorGroup<DenseEngine> {
    /// **The group of a dense model over `cards`** (rank `r` on `cards[r]`, 2 or 4 of them): each rank in turn cut by
    /// [`DenseCut::of`] over `weights`, its engine cut and filled from its pieces ([`DenseShardSource`] over `inner`, the
    /// whole model's one-card source) and, where every layer was read (`layers_limit` `None`), held to the residency
    /// rule's ranges, its loaded bytes then the rule's figure for it ([`DenseCut::rank_weight_bytes`]). The exchange carries the wire [`exchange::wire_for`] answers for `wanted` (`None`: the default).
    ///
    /// # Errors
    /// A shape other than the dense engine's, what [`DenseCut::of`] refuses (an attention the rule keeps whole is refused
    /// by name), a rank that read another share than the rule's, or what the rank's engine refuses.
    pub(crate) fn from_source(
        cards: &[Arc<Card>],
        shape: EngineShape,
        weights: &DenseWeights<'_>,
        inner: &mut dyn WeightSource,
        (limits, layers_limit): (EngineLimits, Option<usize>),
        wanted: Option<exchange::ExchangeWire>,
        kv_e4m3: bool,
    ) -> R<Self> {
        if !shape.is_dense() {
            return Err(EngineError(
                "the dense engine's tensor group runs a dense model; this shape is the hybrid engine's".into(),
            ));
        }
        let ranks = cards.len();
        let wire = exchange::wire_for(ranks, wanted);
        let exchanges = exchange::flag_group(cards, exchange_capacity(&shape, &limits), wire)?;
        let mut built = Vec::with_capacity(ranks);
        for (rank, (card, exchange)) in cards.iter().zip(exchanges).enumerate() {
            let cut = DenseCut::of(weights.model, rank, ranks)?;
            let mut source = DenseShardSource {
                inner: &mut *inner,
                records: weights.records,
                read: weights.read,
                cut: &cut,
                held: Vec::new(),
            };
            let (rank_shape, whole_attention) = cut.rank_shape(&shape.dense())?;
            let place = DenseRankPlace {
                exchange: Box::new(exchange),
                whole_attention,
                rank,
                replicated_key_heads: false,
                slice: None,
            };
            let engine = DenseEngine::cut_rank(
                card,
                &rank_shape,
                &mut source,
                (limits, layers_limit),
                place,
                kv_e4m3,
            )?
            .filled_from(&mut source)?;
            // a rank that read every layer is held to the rule's ranges and answers the bytes the rule places on it
            let held = match layers_limit {
                None => {
                    source.hold_to_residency()?;
                    cut.rank_weight_bytes()?
                }
                Some(_) => source.held.iter().map(|(start, end)| end - start).sum(),
            };
            built.push((engine, held));
        }
        Ok(Self::of(shape, built, wire))
    }

    /// **The group of the llama GGUF at `path`** over `cards`, read as a sealed load reads its arena: the file's offsets
    /// are the weights span, its K-quant matrices that span's tensors and its `f32` vectors constants
    /// ([`DenseFile::of`]); `limits`, `layers_limit` and `wanted` as [`Self::from_source`].
    ///
    /// # Errors
    /// A file that does not open, a tensor of a type the dense group does not cut, or what [`Self::from_source`]
    /// refuses.
    pub fn load(
        cards: &[Arc<Card>],
        path: &Path,
        limits: EngineLimits,
        layers_limit: Option<usize>,
        wanted: Option<exchange::ExchangeWire>,
    ) -> R<Self> {
        let mut file = GgufFile::open(path).map_err(fail)?;
        let shape = DenseShape::of(&file)?;
        let held = DenseFile::of(&file, &shape)?;
        let reader = Mutex::new(std::fs::File::open(path).map_err(fail)?);
        let read = |at: u64, out: &mut [u8]| -> R<()> {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = reader.lock().unwrap_or_else(PoisonError::into_inner);
            file.seek(SeekFrom::Start(at)).map_err(fail)?;
            file.read_exact(out).map_err(fail)
        };
        let weights = DenseWeights {
            model: &held.model,
            records: &held.records,
            read: &read,
        };
        Self::from_source(
            cards,
            EngineShape::of_dense(&shape),
            &weights,
            &mut GgufSource(&mut file),
            (limits, layers_limit),
            wanted,
            false,
        )
    }

    /// Each rank's own shape (its heads and its feed-forward), in rank order.
    #[must_use]
    pub fn rank_shapes(&self) -> Vec<EngineShape> {
        self.ranks
            .iter()
            .map(|rank| EngineShape::of_dense(rank.shape()))
            .collect()
    }

    /// **The bytes each rank's weights take on its card**, in rank order, as its build counted them
    /// ([`DenseEngine::held_on_card_bytes`]): the figure its placement answers ([`DenseCut::rank_weights_on_card`]).
    #[must_use]
    pub fn weights_on_cards(&self) -> Vec<u64> {
        self.ranks
            .iter()
            .map(|rank| rank.held_on_card_bytes().0)
            .collect()
    }

    /// Writes seat `slot`'s block-table row on every rank. The pools are whole at the cut, so a write maps nothing and
    /// refuses only the limits every rank shares: rank zero refuses before anything is written.
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::set_table_row`] refuses; a later rank's refusal fences the group.
    pub fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        self.in_rank_order("a table row", |rank| rank.set_table_row(slot, row))
    }

    /// **One block word on every rank, in rank order** (ADR-0052 amendment of 2026-12-07: a word of the shared table on a
    /// group): rank zero's refusal is the word's, nothing written; a later rank's leaves the ranks before it written, a
    /// table nobody can name, and fences the group.
    ///
    /// # Errors
    /// A fenced group, rank zero's refusal, or the fence a later rank's refusal sets.
    fn in_rank_order(
        &mut self,
        what: &str,
        mut word: impl FnMut(&mut DenseEngine) -> R<()>,
    ) -> R<()> {
        self.live()?;
        for (index, rank) in self.ranks.iter_mut().enumerate() {
            if let Err(error) = word(rank) {
                if index == 0 {
                    return Err(error);
                }
                return Err(EngineError(self.fence.set(&format!(
                    "rank {index} refused {what} the ranks before it wrote: {error}"
                ))));
            }
        }
        Ok(())
    }

    /// **Whether every rank caches every key head of the model's widest kind** (a Gemma 4 group of query heads shared over
    /// replicated key heads): the group's layout is `whole`, as its placement answers.
    #[must_use]
    pub fn replicates_key_heads(&self) -> bool {
        self.ranks.iter().all(DenseEngine::replicates_key_heads)
    }

    /// Whether the ranks run Gemma 4's program (rank zero's: every rank runs one program).
    #[must_use]
    pub fn runs_gemma4(&self) -> bool {
        self.ranks.first().is_some_and(DenseEngine::runs_gemma4)
    }

    /// **The lanes every rank's pool is laid out by** (Gemma 4's, rank zero's: a Gemma 4 rank's lanes are the model's,
    /// `gemma4_group::rank_block`); `None` for a program of one lane.
    #[must_use]
    pub fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        self.ranks.first().and_then(DenseEngine::kv_lanes)
    }

    /// **The positions a block of every rank's table holds** (rank zero's, [`DenseEngine::table_block_positions`]: a
    /// group cut in sequence slices lays one table of `16 · s`-position blocks on every rank).
    #[must_use]
    pub fn table_block_positions(&self) -> usize {
        self.ranks.first().map_or(
            crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
            DenseEngine::table_block_positions,
        )
    }

    /// **The slices of the widest kind's cut** on the ranks ([`DenseEngine::widest_slices`]): the layout the group answers.
    pub fn widest_slices(&self) -> usize {
        self.ranks.first().map_or(1, DenseEngine::widest_slices)
    }

    /// Writes the entry region `region`'s table row begins at on every rank ([`DenseEngine::write_lane_origin`]), in rank
    /// order ([`Self::in_rank_order`]).
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::write_lane_origin`] refuses; a later rank's refusal fences the group.
    pub fn write_lane_origin(&mut self, region: usize, origin: u32) -> R<()> {
        self.in_rank_order("a lane's origin", |rank| {
            rank.write_lane_origin(region, origin)
        })
    }

    /// Checks seat `slot` against every rank's limits: a dense seat keeps nothing but its table row and its blocks.
    ///
    /// # Errors
    /// A fenced group or a seat outside the limits.
    pub fn reset_slot(&self, slot: usize) -> R<()> {
        self.live()?;
        self.ranks.iter().try_for_each(|rank| rank.check_seat(slot))
    }

    /// Keep the ordinary unanimous refusal only while every rank is still
    /// validating. The worker call has already drained the cards on error.
    /// Track the entire cut, including any earlier capture-slot negotiation.
    fn dense_pass<T>(&mut self, call: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.live()?;
        for rank in &mut self.ranks {
            rank.reset_pass_started();
        }
        let answer = call(self);
        if let Err(error) = &answer
            && self.ranks.iter().any(DenseEngine::pass_started)
        {
            return Err(EngineError(self.fence.set(&error.0)));
        }
        answer
    }

    /// One step of every rank, each on its rank's worker ([`DenseEngine::step`]), returning once every card has finished.
    ///
    /// # Errors
    /// A fenced group, or the first rank's refusal; a step that fails part-way fences the group.
    pub fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let rows: Arc<[StepRow]> = rows.into();
        self.dense_pass(|group| group.together(move |rank| rank.step(&rows, per_seat)))
            .map(drop)
    }

    /// Preflight the entire collective schedule on the host. A rank without
    /// the row capability keeps the whole group on its replicated schedule.
    /// No worker waits at a new host barrier: the existing bounded exchange
    /// reports a stopped peer and the normal group drain precedes fencing.
    pub(super) fn prompt_together<T: Send + 'static>(
        &mut self,
        rows: usize,
        per: usize,
        call: impl Fn(&mut DenseEngine) -> R<T> + Send + Sync + 'static,
    ) -> R<Vec<T>> {
        self.dense_pass(|group| group.dispatch_prompt(rows, per, call))
    }

    // A cut already has a pass boundary around its slot negotiation.
    fn dispatch_prompt<T: Send + 'static>(
        &mut self,
        rows: usize,
        per: usize,
        call: impl Fn(&mut DenseEngine) -> R<T> + Send + Sync + 'static,
    ) -> R<Vec<T>> {
        let ranks = self.ranks.len();
        let mut plans = self
            .ranks
            .iter()
            .enumerate()
            .map(|(i, rank)| rank.muse_rows(i, ranks, rows, per));
        let plan = plans
            .next()
            .flatten()
            .filter(|first| plans.all(|plan| plan.as_ref() == Some(first)));
        let Some(plan) = plan else {
            return self.together(call);
        };
        let plan = Arc::new(plan);
        for rank in &mut self.ranks {
            rank.set_muse_rows(Some(Arc::clone(&plan)));
        }
        let result = self.together(call);
        for rank in &mut self.ranks {
            rank.set_muse_rows(None);
        }
        result
    }

    /// A prompt chunk on every rank ([`DenseEngine::step_prompt`]); `headless` reads no row (a chunk before a prompt's
    /// last), so the ranks stop after the last layer's keys and values.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_prompt(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
        let rows: Arc<[StepRow]> = rows.into();
        let read = if headless {
            tenta_schedule::shared_kv::RowsRead::None
        } else {
            tenta_schedule::shared_kv::RowsRead::Last
        };
        self.prompt_together(rows.len(), per_seat, move |rank| {
            rank.step_reading(&rows, per_seat, read)
        })
        .map(drop)
    }

    /// **A prompt chunk on every rank under a cut budget** (ABI 80; `budget` `None` runs a kept pass to its end and any
    /// other pass whole): the segment is chosen once, by rank zero's layer time ([`DenseEngine::cut_segment`]), and
    /// every rank runs the same layers ([`DenseEngine::step_prompt_layers`]), so every rank stops at the same layer's
    /// start and the exchanges of their segments meet. A kept pass the ranks do not agree on is given up on every rank
    /// first. `true` where the pass ran to its end.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_prompt_cut(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
        budget: Option<std::time::Duration>,
    ) -> R<bool> {
        self.dense_pass(|group| {
            let read = if headless {
                tenta_schedule::shared_kv::RowsRead::None
            } else {
                tenta_schedule::shared_kv::RowsRead::Last
            };
            // Validate every rank before giving up a cut or searching for
            // capture space. The latter can flush another seat's appends.
            for rank in &group.ranks {
                if rank.cuts_prompt_passes() {
                    rank.validate_pass(rows, per_seat, None, read)?;
                }
            }
            let kept: Vec<Option<usize>> = group
                .ranks
                .iter()
                .map(|rank| rank.kept_layer(rows, read))
                .collect();
            if kept.windows(2).any(|pair| pair[0] != pair[1]) {
                group.ranks.iter_mut().for_each(DenseEngine::give_up_cut);
            }
            let mut segment = group
                .ranks
                .first()
                .and_then(|rank| rank.cut_segment(rows, per_seat, read, budget));
            // (a cut that opens captures past every rank's drafter's first prompt slot, or the pass runs whole)
            if segment.is_some_and(|(from, _)| from == 0)
                && !group
                    .together(DenseEngine::layered_drafter_holds_a_kept_slot)?
                    .into_iter()
                    .all(|holds| holds)
            {
                segment = None;
            }
            let rows: Arc<[StepRow]> = rows.into();
            let ended = group.dispatch_prompt(rows.len(), per_seat, move |rank| {
                rank.step_prompt_layers(&rows, per_seat, read, segment)
            })?;
            Ok(ended.first().copied().unwrap_or(true))
        })
    }

    /// **Whether every rank keeps a cut pass on `seat`** (ABI 80): its call goes on unprepared; ranks that disagree give
    /// it up at the next segment ([`Self::step_prompt_cut`]), the seat prepared again.
    #[must_use]
    pub fn walks_a_cut(&self, seat: usize) -> bool {
        !self.ranks.is_empty() && self.ranks.iter().all(|rank| rank.cut_holds_seat(seat))
    }

    /// **Whether every rank may cut a lone prompt pass** (ABI 80, [`DenseEngine::cuts_prompt_passes`]).
    #[must_use]
    pub fn cuts_prompt_passes(&self) -> bool {
        !self.ranks.is_empty() && self.ranks.iter().all(DenseEngine::cuts_prompt_passes)
    }

    /// **A word that moves seat `slot` gives up the pass a cut kept on it** on every rank (ABI 80).
    pub fn drop_prompt_cut(&mut self, slot: usize) {
        for rank in &mut self.ranks {
            rank.drop_prompt_cut(slot);
        }
    }

    /// A decode step and its greedy picks: [`Self::step`], then rank zero's [`Self::greedy_picks`].
    ///
    /// # Errors
    /// As [`Self::step`] and [`Self::greedy_picks`].
    pub fn step_picks(&mut self, rows: &[StepRow]) -> R<Vec<[u32; 4]>> {
        self.step(rows, 1)?;
        self.greedy_picks(rows.len())
    }

    /// Whether every rank can leave a decode step on its card ([`DenseEngine::defers_steps`]): the ranks meet at their
    /// exchanges on the cards, so no host turn lies between a rank's step and its peers'.
    #[must_use]
    pub fn defers_steps(&self) -> bool {
        self.ranks.iter().all(DenseEngine::defers_steps)
    }

    /// **Starts a decode step on every rank and returns without waiting** (ABI 36 group 35): each rank's
    /// [`DenseEngine::step_submit`] on its worker, rank zero's logits copied to its page-locked block; the flight completes
    /// once every rank's card has passed its step ([`CardStepFlight::joined`]).
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_submit(&mut self, rows: &[StepRow]) -> R<CardStepFlight> {
        let rows: Arc<[StepRow]> = rows.into();
        let flights =
            self.dense_pass(|group| group.together(move |rank| rank.step_submit(&rows)))?;
        CardStepFlight::joined(flights)
            .ok_or_else(|| EngineError("a tensor group of no rank".into()))
    }

    /// Whether every rank's card has passed the step in `flight`, without waiting.
    ///
    /// # Errors
    /// A fenced group or a driver refusal.
    pub fn step_done(&self, flight: &CardStepFlight) -> R<bool> {
        self.live()?;
        flight.is_complete().map_err(fail)
    }

    /// **Waits for the step in `flight` on every card and writes rank zero's rows**, row `j` into `into[j]`
    /// ([`DenseEngine::step_collect`]), once every rank's exchange is found whole ([`Self::landed`]).
    ///
    /// # Errors
    /// As [`Self::landed`], or what [`DenseEngine::step_collect`] refuses.
    pub fn step_collect(
        &mut self,
        flight: &CardStepFlight,
        into: &mut [&mut [f32]],
        copiers: usize,
    ) -> R<()> {
        let slot = self.head()?.pick_slot();
        self.landed(flight, slot)?;
        self.ranks[0].step_collect(flight, into, copiers)
    }

    /// Whether every rank can chain greedy decode steps ([`DenseEngine::chain_supported`]).
    #[must_use]
    pub fn chain_supported(&self) -> bool {
        self.ranks.iter().all(DenseEngine::chain_supported)
    }

    /// Whether queueing a decode step of these rows behind a step in flight would make the host wait for any rank's card
    /// ([`DenseEngine::chain_would_drain`]).
    #[must_use]
    pub fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        self.ranks.iter().any(|rank| rank.chain_would_drain(rows))
    }

    /// **Starts a greedy decode step on every rank and returns without waiting** (ABI 44 group 41, AMD's design of the
    /// group chain, `evidence/TF-P02-104/gemma4-amd-tensor-group-served-20261207.md` section 9): each rank queues its pass
    /// on its own card and makes the picks there into pick slot `slot`, `chain` copying the rows' tokens from the previous
    /// ticket's picks on that card, so no host turn lies between two chained steps; [`Self::collect_greedy`] holds the
    /// ranks' picks to one another.
    ///
    /// # Errors
    /// As [`Self::step`], and a chain that names a row the rows do not have.
    pub fn submit_greedy(
        &mut self,
        rows: &[StepRow],
        chain: Option<(usize, Vec<u32>)>,
        slot: usize,
    ) -> R<CardStepFlight> {
        let rows: Arc<[StepRow]> = rows.into();
        let flights = self.dense_pass(|group| {
            group.together(move |rank| rank.submit_picks(&rows, chain.clone(), &[], slot))
        })?;
        CardStepFlight::joined(flights)
            .ok_or_else(|| EngineError("a tensor group of no rank".into()))
    }

    /// **Waits for the step of [`Self::submit_greedy`] on every card and answers its picks**, rank zero's from pick slot
    /// `slot`, once every rank's exchange is found whole ([`Self::landed`]) and **every rank made the same picks**: a
    /// rank whose picks differ (its rows are not the group's) fences the group, named with the first row that differs.
    ///
    /// # Errors
    /// As [`Self::landed`], or picks that differ between ranks.
    pub fn collect_greedy(&self, flight: &CardStepFlight, slot: usize) -> R<Vec<[u32; 4]>> {
        self.landed(flight, slot)?;
        let rows = flight.rows();
        let head = self.ranks[0].staged_picks(slot, rows);
        for (index, rank) in self.ranks.iter().enumerate().skip(1) {
            let picks = rank.staged_picks(slot, rows);
            if let Some(row) = (0..rows).find(|&row| picks[row] != head[row]) {
                return Err(EngineError(self.fence.set(&format!(
                    "rank {index} picked token {} for row {row} of a chained step where rank 0 picked {}",
                    picks[row][0], head[row][0]
                ))));
            }
        }
        Ok(head)
    }

    /// **Waits for a step left on the cards and reads each rank's exchange record of it** (copied behind the step into pick
    /// slot `slot`'s, [`DenseEngine::staged_record`]): a step that failed on a card, or a rank whose exchange stopped during
    /// it (the step's sums are not the group's), fences the group, the rank that timed out named first, as
    /// [`Self::together`] names it.
    ///
    /// # Errors
    /// A fenced group, the failure or the stop.
    fn landed(&self, flight: &CardStepFlight, slot: usize) -> R<()> {
        self.live()?;
        if let Err(error) = flight.wait() {
            return Err(EngineError(
                self.fence
                    .set(&format!("a rank's step left on its card failed: {error:?}")),
            ));
        }
        let records: Vec<Option<StopRecord>> = self
            .ranks
            .iter()
            .map(|rank| rank.staged_record(slot))
            .collect();
        let described = |pick: fn(&StopRecord) -> bool| {
            records.iter().enumerate().find_map(|(rank, record)| {
                record.filter(pick).and_then(|record| record.describe(rank))
            })
        };
        match described(StopRecord::timed_out).or_else(|| described(StopRecord::stopped)) {
            Some(why) => Err(EngineError(self.fence.set(&why))),
            None => Ok(()),
        }
    }

    /// Rank zero, whose logits and picks the group answers.
    fn head(&self) -> R<&DenseEngine> {
        self.live()?;
        self.ranks
            .first()
            .ok_or_else(|| EngineError("a tensor group of no rank".into()))
    }

    /// Row `row`'s logits of the last step, rank zero's ([`DenseEngine::logits`]).
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::logits`] refuses.
    pub fn logits(&self, row: usize) -> R<Vec<f32>> {
        self.head()?.logits(row)
    }

    /// The logits of the listed rows of the last step into `into`, rank zero's (`StepEngine::logits_rows_into`).
    ///
    /// # Errors
    /// A fenced group, a destination of another width, or what [`DenseEngine::logits`] refuses.
    pub fn logits_rows_into(&mut self, wanted: &[usize], into: &mut [&mut [f32]]) -> R<()> {
        self.head()?;
        crate::plugin::StepEngine::logits_rows_into(&mut self.ranks[0], wanted, into)
    }

    /// The logits of the first `into.len()` rows of the last step, rank zero's (`StepEngine::logits_into`).
    ///
    /// # Errors
    /// As [`Self::logits_rows_into`].
    pub fn logits_into(&mut self, into: &mut [&mut [f32]]) -> R<()> {
        self.head()?;
        crate::plugin::StepEngine::logits_into(&mut self.ranks[0], into)
    }

    /// The greedy picks of the first `rows` rows of the last step, rank zero's ([`DenseEngine::greedy_picks`]).
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::greedy_picks`] refuses.
    pub fn greedy_picks(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        self.head()?.greedy_picks(rows)
    }

    /// The sampled picks of the listed rows of the last step, rank zero's ([`DenseEngine::sampled_picks`]).
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::sampled_picks`] refuses.
    pub fn sampled_picks(
        &self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        self.head()?.sampled_picks(picks)
    }

    /// The speculative picks of the listed rows of the last step, rank zero's ([`DenseEngine::speculative_picks`]).
    ///
    /// # Errors
    /// A fenced group, or what [`DenseEngine::speculative_picks`] refuses.
    pub(crate) fn speculative_picks(
        &self,
        picks: &[crate::sampled_picker::JudgedRow],
    ) -> R<Option<Vec<tenta_device::plugin::repr::SpeculativePickRepr>>> {
        self.head()?.speculative_picks(picks)
    }

    /// The draw `seat` drafts under from now on, on every rank ([`DenseEngine::layered_draft_under`]): the ranks plan alike.
    pub(crate) fn layered_draft_under(
        &mut self,
        seat: usize,
        draw: Option<(usize, tenta_device::plugin::repr::SamplingParamsRepr)>,
    ) {
        self.every_drafter(|rank| rank.layered_draft_under(seat, draw));
    }

    /// `tokens` as the records of `draft_sampled`, rank zero's ([`DenseEngine::layered_drawn`]).
    pub(crate) fn layered_drawn(
        &self,
        walk: (usize, usize, u32),
        tokens: &[u32],
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> usize {
        self.ranks
            .first()
            .map_or(0, |rank| rank.layered_drawn(walk, tokens, out))
    }

    /// **Attaches the dense program's DFlash drafter split over the ranks**: every rank its share
    /// ([`DenseEngine::attach_layered_drafter`], `DrafterShare` of its rank), each checked to divide before any rank's
    /// drafter is given up; a refusal leaves every old drafter in place.
    ///
    /// # Errors
    /// A fenced group, a drafter that does not divide over the group, or a rank's refusal.
    pub fn attach_layered_drafter(
        &mut self,
        shape: &tenta_execution_artifact::DFlashShape,
        projections: tenta_execution_artifact::DFlashEncoding,
        image: &[u8],
    ) -> R<()> {
        self.live()?;
        let ranks = self.ranks.len();
        if (0..ranks).any(|rank| crate::engine::DrafterShare::of(shape, rank, ranks).is_none()) {
            return Err(EngineError(format!(
                "the drafter's {} query heads, {} key heads and {}-wide feed-forward do not divide over {ranks} cards",
                shape.heads, shape.kv_heads, shape.hidden_dim
            )));
        }
        install_together(
            self.ranks
                .iter_mut()
                .map(|rank| rank.prepare_layered_drafter(shape, projections, image)),
        )
    }

    /// Takes Gemma 4's drafter away from every rank.
    pub fn detach_layered_drafter(&mut self) {
        for rank in &mut self.ranks {
            rank.detach_layered_drafter();
        }
    }

    /// **One bookkeeping word of the drafter on every rank** (no launch: a context's start, release or expectation, a
    /// verify's commit or cancel), so every rank's shared bookkeeping stands alike.
    pub(crate) fn every_drafter(&mut self, mut word: impl FnMut(&mut DenseEngine)) {
        for rank in &mut self.ranks {
            word(rank);
        }
    }

    /// **The seats whose drafter contexts the ranks hold apart** (one rank holds none, or stands elsewhere): a rank that let
    /// seats go alone (a waiting append its device refused) leaves them so.
    fn drafter_seats_apart(&self) -> Vec<usize> {
        let held = |rank: &DenseEngine, seat: usize| {
            rank.layered_drafter()
                .and_then(|drafter| drafter.contexts().held(seat))
        };
        let seats = self
            .ranks
            .iter()
            .filter_map(|rank| {
                rank.layered_drafter()
                    .map(|drafter| drafter.contexts().seats())
            })
            .max()
            .unwrap_or(0);
        (0..seats)
            .filter(|&seat| {
                let mut ranks = self.ranks.iter().map(|rank| held(rank, seat));
                let first = ranks.next().flatten();
                ranks.any(|other| other != first)
            })
            .collect()
    }

    /// **Whether every rank answers `ask` of its drafter** (a seat's context standing where a draft needs it).
    pub(crate) fn all_drafters(&self, ask: impl Fn(&DenseEngine) -> bool) -> bool {
        !self.ranks.is_empty() && self.ranks.iter().all(ask)
    }

    /// Rank zero, for a figure every rank answers alike (a drafter's block, a chain's refusal).
    pub(crate) fn head_rank(&self) -> Option<&DenseEngine> {
        self.ranks.first()
    }

    /// **A verify pass over `runs` on every rank** (`StepEngine::verify_step` of each: the decode step over the proposed
    /// rows, the drafter noting where each run began).
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn verify_step(&mut self, runs: &[crate::engine::SpeculativeRun]) -> R<()> {
        let runs: Arc<[crate::engine::SpeculativeRun]> = runs.into();
        self.dense_pass(|group| {
            group.together(move |rank| crate::plugin::StepEngine::verify_step(rank, &runs))
        })
        .map(drop)
    }

    /// **One draft of up to `want` proposals for `seat` at `position` after `anchor`, the drafter split over the ranks**
    /// (vLLM 0.34's layout: the target's group, each rank its heads and feed-forward rows, the row-parallel products
    /// all-reduced). Every rank plans the draft from its own bookkeeping on its worker; **the ranks must plan alike before
    /// any of them launches**, since a pass waits in the exchange for every rank: where their plans differ, or some ranks
    /// fail to plan and others do not ([`ranks_apart`]), every rank lets the seats go (they draft nothing until they start
    /// again), never a fence; a failure every rank planned alike is settled as [`Self::together`] settles it. Each pass then
    /// runs on every rank at once ([`DenseEngine::layered_draft_pass`]), rank zero's proposals noted on every rank. A rank
    /// that fails once every rank planned alike fences the group ([`Self::together`]).
    ///
    /// # Errors
    /// A fenced group, a failure every rank planned alike, or a rank's failure in a pass.
    pub fn layered_draft(
        &mut self,
        seat: usize,
        position: usize,
        anchor: u32,
        want: usize,
    ) -> R<Vec<u32>> {
        let want = want.clamp(1, tenta_pool_runtime::draft_contexts::DRAFT_BLOCK - 1);
        let requests = [(seat, position, anchor)];
        let plans = self.on_every_rank(move |rank| {
            rank.layered_draft_plan(&[(seat, position, anchor)], want)
                .map(|plan| (plan.drafting, plan.answers))
        })?;
        if plans.iter().all(Result::is_err) {
            return self.settled(plans).map(|_| Vec::new());
        }
        if ranks_apart(&plans).is_some() {
            // a rank whose waiting appends failed to queue let their seats go on its own: those seats go on every rank
            let seats: Vec<usize> = std::iter::once(seat)
                .chain(
                    plans
                        .iter()
                        .flatten()
                        .flat_map(|(drafting, _)| drafting.iter().map(|run| run.0)),
                )
                .chain(self.drafter_seats_apart())
                .collect();
            self.every_drafter(|rank| {
                for &held in &seats {
                    crate::plugin::StepEngine::dflash_release(rank, held);
                }
            });
            return Ok(Vec::new());
        }
        let mut plans = plans.into_iter().flatten();
        let Some((drafting, first)) = plans.next() else {
            return Err(EngineError("a tensor group of no rank".into()));
        };
        let mut answers: Vec<Vec<Vec<u32>>> = std::iter::once(first)
            .chain(plans.map(|(_, answers)| answers))
            .collect();
        let most = self
            .ranks
            .first()
            .map_or(1, DenseEngine::layered_draft_pass_requests);
        for pass in drafting.chunks(most) {
            let run: Arc<[(usize, usize, u32)]> = pass.into();
            let picked = self.together(move |rank| rank.layered_draft_pass(&run, want))?;
            let head = picked.into_iter().next().unwrap_or_default();
            for (rank, answers) in self.ranks.iter_mut().zip(&mut answers) {
                rank.layered_drafted(&requests, pass, head.clone(), answers)?;
            }
        }
        Ok(answers
            .into_iter()
            .next()
            .and_then(|answers| answers.into_iter().next())
            .unwrap_or_default())
    }

    /// **A verify's commits on every rank's drafter** (`StepEngine::commit_verified` of each: the seats checked, then each
    /// drafter's context kept to what its commit kept). Every rank checks every seat before it keeps anything, so a refusal
    /// every rank answered alike changed nothing and is answered; **ranks that answer apart** ([`ranks_apart`]) hold
    /// drafter contexts that no longer agree, and every later draft would plan apart, so the group is fenced, named.
    ///
    /// # Errors
    /// A fenced group, a refusal every rank answered alike, or the fence of ranks that answered apart.
    pub(crate) fn commit_verified(&mut self, commits: &[(u32, usize)]) -> R<()> {
        self.live()?;
        let answers: Vec<R<()>> = self
            .ranks
            .iter_mut()
            .map(|rank| crate::plugin::StepEngine::commit_verified(rank, commits))
            .collect();
        if let Some(apart) = ranks_apart(&answers) {
            return Err(EngineError(self.fence.set(&format!(
                "the ranks' drafters committed a verify apart: {apart}"
            ))));
        }
        answers.into_iter().find(Result::is_err).unwrap_or(Ok(()))
    }

    /// Whether the half-probability prompt attention is on (every rank alike).
    #[must_use]
    pub fn half_prompt_attention(&self) -> bool {
        self.ranks
            .first()
            .is_some_and(DenseEngine::half_prompt_attention)
    }

    /// The width the ranks' split attention accumulates in (rank zero's: every rank runs the same programs).
    #[must_use]
    pub fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        self.ranks.first().and_then(DenseEngine::split_accumulate)
    }

    /// Whether every rank's one-row attention is the tensor-core one.
    #[must_use]
    pub fn has_flash_decode(&self) -> bool {
        self.ranks.iter().all(DenseEngine::has_flash_decode)
    }

    /// Turns the half-probability prompt attention on or off on every rank, or on none: ranks turned on before one
    /// that refuses go back.
    ///
    /// # Errors
    /// What [`DenseEngine::set_half_prompt_attention`] refuses.
    pub fn set_half_prompt_attention(&mut self, on: bool) -> R<()> {
        let before: Vec<bool> = self
            .ranks
            .iter()
            .map(DenseEngine::half_prompt_attention)
            .collect();
        for at in 0..self.ranks.len() {
            if let Err(error) = self.ranks[at].set_half_prompt_attention(on) {
                for (rank, was) in self.ranks.iter_mut().zip(&before).take(at) {
                    let _ = rank.set_half_prompt_attention(*was);
                }
                return Err(error);
            }
        }
        Ok(())
    }
}

/// **A llama GGUF read as a sealed dense arena**: a record of every tensor at its file offset (its K-quant matrices
/// in the weights span as ggml's rows, codes 3 and 4; its `f32` vectors constants) and the residency rule's model of
/// the manifest those records make.
struct DenseFile {
    records: Vec<ResidentMetadataSource>,
    model: ShardModel,
}

impl DenseFile {
    /// The records and the residency model of `file`, of dense shape `shape`.
    ///
    /// # Errors
    /// A tensor of a type the dense group does not cut (it reads `Q4_K`, `Q6_K` and `f32`), or what the residency rule
    /// refuses of the manifest.
    fn of(file: &GgufFile, shape: &DenseShape) -> R<Self> {
        let hash = |schema: &str| -> R<ContentHash> {
            Ok(ContentHash::new(
                SchemaId::of_source(schema).map_err(fail)?,
                [0; 32],
            ))
        };
        let tensor_hash = hash("tentaforge-model-tensor")?;
        let mut records = Vec::with_capacity(file.tensors.len());
        for (name, tensor) in &file.tensors {
            let elements: u64 = tensor.dims.iter().product();
            let (span, code, block, length) = match tensor.ty {
                GGML_F32 => (COMPONENT_CONSTANTS, 0, 4, elements * 4),
                GGML_Q4_K => (COMPONENT_WEIGHTS, 3, 144, elements / 256 * 144),
                GGML_Q6_K => (COMPONENT_WEIGHTS, 4, 210, elements / 256 * 210),
                other => {
                    return Err(EngineError(format!(
                        "{name}: the dense engine's tensor group reads Q4_K, Q6_K and f32 tensors, not ggml type {other}"
                    )));
                }
            };
            let (rows, columns) = match tensor.dims.as_slice() {
                [k, n] => (*n, *k),
                _ => (elements, 1),
            };
            records.push(ResidentMetadataSource {
                name: name.clone(),
                source_artifact_hash: hash("gguf-artifact")?,
                source_byte_offset: tensor.offset,
                source_byte_length: length,
                source_dimensions: tensor.dims.clone(),
                source_encoding: code,
                source_content_hash: hash("tentaforge-model-source")?,
                destination_span: span,
                destination_offset: tensor.offset,
                destination_length: length,
                destination_rows: u32::try_from(rows).map_err(fail)?,
                destination_columns: u32::try_from(columns).map_err(fail)?,
                destination_groups: 0,
                destination_encoding: code,
                destination_group_shift: 0,
                destination_row_padding: 0,
                destination_block_bytes: block,
                destination_alignment: 1,
            });
        }
        records.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        let profile = tenta_execution_artifact::resident_profiles()
            .map_err(fail)?
            .iter()
            .find(|profile| profile.name == crate::plugin::NVIDIA_DENSE_PROFILE_NAME)
            .ok_or_else(|| EngineError("no dense resident profile".into()))?
            .descriptor();
        let manifest = ExecutionManifest {
            profile,
            model_snapshot_hash: hash("model-snapshot")?,
            binding_schema_id: "decode-v1".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: hash("tentaforge-binding-schema")?,
            schedule_class: 0,
            schedule_hash: hash("tentaforge-execution-schedule")?,
            spans: Vec::new(),
            tensors: records
                .iter()
                .filter(|record| record.destination_span == COMPONENT_WEIGHTS)
                .map(|record| ManifestTensorDescriptor {
                    role: 0,
                    name: record.name.clone(),
                    dimensions: record.source_dimensions.clone(),
                    encoding: record.destination_encoding,
                    span: COMPONENT_WEIGHTS,
                    offset: record.destination_offset,
                    length: record.destination_length,
                    alignment: 1,
                    chunks: Vec::new(),
                    hash: tensor_hash.clone(),
                    provenance: String::new(),
                })
                .collect(),
            sections: Vec::new(),
            regions: Vec::new(),
        };
        let model = ShardModel::of_manifest(&manifest, &dense_facts(shape)).map_err(fail)?;
        Ok(Self { records, model })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failed second preparation drops the first candidate and leaves both
    /// live states callable, including a retry of the original host link.
    #[test]
    fn a_pair_installs_only_after_both_drafters_are_ready() {
        use std::rc::Rc;
        let old = Rc::new(1);
        let new = Rc::new(2);
        let mut ranks = [(None, 0), (None, 0)];
        let replace =
            |ranks: &mut [(Option<Rc<i32>>, usize); 2], next: &Rc<i32>, fail: Option<usize>| {
                install_together(ranks.iter_mut().enumerate().map(|(rank, (slot, epoch))| {
                    if Some(rank) == fail {
                        return Err(EngineError("injected construction failure".into()));
                    }
                    let candidate = Rc::clone(next);
                    Ok(move || {
                        *epoch += 1;
                        *slot = Some(candidate);
                    })
                }))
            };
        assert!(replace(&mut ranks, &old, Some(1)).is_err());
        assert_eq!(ranks, [(None, 0), (None, 0)]);
        replace(&mut ranks, &old, None).expect("first attach");
        for fail in [0, 1] {
            assert!(replace(&mut ranks, &new, Some(fail)).is_err());
            assert_eq!(Rc::strong_count(&new), 1);
            for (slot, epoch) in &ranks {
                assert!(Rc::ptr_eq(slot.as_ref().expect("old drafter"), &old));
                assert_eq!(*epoch, 1);
            }
        }
        replace(&mut ranks, &new, None).expect("swap");
        assert_eq!(Rc::strong_count(&old), 1);
        assert!(
            ranks
                .iter()
                .all(|(slot, epoch)| slot.as_deref() == Some(&2) && *epoch == 2)
        );
    }

    /// **Ranks answer apart where one refused and another answered, or where their answers or refusals differ** (the
    /// review of 670c54766, its Mediums 3 and 4): a draft plan one rank failed releases the seats instead of fencing the
    /// group, and commits the ranks answered apart fence it instead of letting their drafters drift.
    ///
    /// **Mutation caught:** a one-sided refusal read as alike (the refusals alone compared), or two different answers read
    /// as alike.
    #[test]
    fn ranks_that_answer_apart_are_named() {
        let refused = |why: &str| -> R<u32> { Err(EngineError(why.into())) };
        assert_eq!(ranks_apart::<u32>(&[]), None);
        assert_eq!(ranks_apart(&[Ok(3), Ok(3)]), None);
        assert_eq!(ranks_apart(&[refused("short"), refused("short")]), None);
        assert_eq!(
            ranks_apart(&[Ok(3), refused("short")]).as_deref(),
            Some("rank 0 answered, rank 1 refused: short")
        );
        assert_eq!(
            ranks_apart(&[refused("short"), Ok(3)]).as_deref(),
            Some("rank 0 refused: short, rank 1 answered")
        );
        assert!(ranks_apart(&[Ok(3), Ok(4)]).is_some());
        assert!(ranks_apart(&[refused("short"), refused("gone")]).is_some());
        assert_eq!(
            ranks_apart(&[Ok(3), Ok(3), Ok(3), refused("gone")]).as_deref(),
            Some("rank 0 answered, rank 3 refused: gone")
        );
    }
}
