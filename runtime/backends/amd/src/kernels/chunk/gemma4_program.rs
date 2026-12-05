// =============================================================================
// File: gemma4_program.rs
// Description: Gemma 4's text program as a program of AMD's dense engine (the owner's order of 2026-12-02: kind 16 is a dense model like the others, not a side engine): its constructor cuts the engine's one pool over the model's KvRows, places its weights arena with the per-layer token table first to leave the card (place_gather_part), and steps the program over the engine's seats, rows and roads.
// Example: let engine = NativePrefillEngine::with_gemma4(metadata, extent, WeightsOnCard::Fit, 0, Some(card), budget)?;
// =============================================================================

use super::*;
use crate::kernels::gemma4::{
    Gemma4Engine, Gemma4PoolView, Gemma4Run, Gemma4Weights, Picked, RowDraw, StepAnswers,
};
use tenta_execution_artifact::ResidentMetadata;
use tenta_pool_runtime::KvRows;
use tenta_schedule::shared_kv::RowsRead;

/// **Gemma 4's part of a dense engine** ([`ProgramPart::Gemma4`]): its weights arena (the engine's placement, tiers and
/// reports read it as they read the Bielik plan's), its resident metadata, where its table's part lies, and the
/// program, made once the weights are written ([`NativePrefillEngine::make_gemma4_resident`]).
pub(crate) struct Gemma4Part {
    pub(super) weights: WeightArena,
    pub(super) metadata: ResidentMetadata,
    /// Where the per-layer token table's part begins and whether it lies in host memory.
    pub(super) table_part: (u64, bool),
    pub(super) engine: Option<Gemma4Engine>,
    /// **The rows a batched decode answered**, in its streams' order, until the batched head's readers take them
    /// ([`NativePrefillEngine::gemma4_take_rows`]): the Bielik plan's batched step leaves its rows on the card for the
    /// head the same way.
    pub(super) pending: Vec<Vec<f32>>,
}

impl Gemma4Part {
    /// The model's layer count, from its metadata.
    pub(super) fn layers(&self) -> usize {
        self.metadata
            .gemma4
            .as_ref()
            .map_or(0, |block| block.layers.len())
    }

    /// The model's vocabulary, from its metadata.
    pub(super) fn vocabulary(&self) -> usize {
        self.metadata
            .gemma4
            .as_ref()
            .map_or(0, |block| block.vocabulary as usize)
    }
}

/// **The refusal of a Gemma 4 arena whose weights the card does not hold** (the coordinator's decision of 2026-12-02:
/// card-resident first): only the per-layer token table may leave the card, whole, by `place_gather_part`'s rule.
pub(crate) const GEMMA4_SPLIT_WEIGHTS_REFUSED: &str = "a Gemma 4 model's weights split past the per-layer token \
     table, or streamed, are not served yet (ADR-0016 amendment of 2026-12-02, slice 5): the card holds the arena \
     whole, or all of it but the table";

impl NativePrefillEngine {
    /// **A dense engine running Gemma 4's text program** (profile kind 16): one card, never a stage of a span or a rank
    /// of a group; the engine's one pool cut over the model's `KvRows` (a key and a value arena a row, half precision,
    /// [`cut_dense_pool`]), under the one byte budget where `budget` names it; the weights arena placed whole on the
    /// card, or with its per-layer token table's part alone in host memory where the card cannot hold it
    /// (`place_gather_part`); anything else refused by name ([`GEMMA4_SPLIT_WEIGHTS_REFUSED`]).
    ///
    /// # Errors
    ///
    /// Metadata that is not a Gemma 4 image, a card that cannot be opened, a weights placement that splits or streams
    /// past the table, or the pool's refusal.
    pub(crate) fn with_gemma4(
        metadata: ResidentMetadata,
        extent: CacheExtent,
        weights_on_card: WeightsOnCard,
        kv_in_host: u64,
        card: Option<crate::submit::NativeContext>,
        budget: Option<DenseBudget>,
    ) -> io::Result<Self> {
        let CacheExtent {
            regions: sequences,
            positions,
            pool,
        } = extent;
        let rows = KvRows::of(&metadata.shape).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "the Gemma 4 shape states no key/value rows",
            )
        })?;
        let [_, part] =
            tenta_execution_artifact::gemma4_weight_parts(&metadata).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("the Gemma 4 weights parts: {error}"),
                )
            })?;
        let arena_bytes = part.offset + part.length;
        let runner = match card {
            Some(card) => crate::kernels::qwen::DispatchRunner::open_unprobed_on(card)?,
            None => crate::kernels::qwen::DispatchRunner::open_unprobed()?,
        };
        let context = runner.context();
        let started_with = budget_baseline(context, pool)?;
        let geometry = dense_geometry_of(sequences, positions, rows.row_elements())?;
        let streams = crate::kernels::catalogue::CacheStreams::HALF;
        let place = |on_card: WeightsOnCard| {
            place_dense_weights(DenseWeightsAsk {
                context,
                streaming: None,
                window: None,
                bytes: arena_bytes,
                on_card,
                started_with,
                pool,
                geometry,
                cache_layers: rows.rows(),
                streams,
            })
        };
        // **the table is the first to leave the card, and whole** (decision 5): the fit's own answer, and where it
        // could not hold the arena, the arena placed again with the card holding at most its head before the table
        let mut weights = place(weights_on_card)?;
        let on_card = weights.tiers().card_bytes();
        let mut table_in_host = false;
        if on_card < arena_bytes {
            let gather = tenta_placement::place_gather_part(
                arena_bytes,
                on_card,
                tenta_placement::GatherPart {
                    start: part.offset,
                    row_bytes: part.row_bytes,
                },
                crate::kernels::working::CHUNK_TOKENS as u64,
            )
            .ok_or_else(|| io::Error::other(GEMMA4_SPLIT_WEIGHTS_REFUSED))?;
            drop(weights);
            weights = place(WeightsOnCard::AtMost(gather.card))?;
            table_in_host = true;
        }
        let held = weights.tiers().card_bytes();
        if weights.tiers().first_streamed_layer().is_some()
            || (held < arena_bytes && held != part.offset)
        {
            return Err(io::Error::other(format!(
                "{GEMMA4_SPLIT_WEIGHTS_REFUSED} (the card holds {held} of {arena_bytes} bytes, the table begins at \
                 {})",
                part.offset
            )));
        }
        // (a staged pass reads a row its layers share apart once a reading, each into the set the row's window names:
        // `KvRows::stage_sets`; asked only where a disk tier is)
        let stage_sets = match budget
            .as_ref()
            .and_then(|budget| budget.disk_store.as_ref())
        {
            Some(_) => Some(rows.stage_sets().ok_or_else(|| {
                io::Error::other("a Gemma 4 pool whose rows no staged pass can read over two sets")
            })?),
            None => None,
        };
        let DensePoolCut {
            fitted_from,
            fitted_to,
            block_table,
            key_cache,
            value_cache,
            pool_ledger,
            kv_extents,
            map,
            transfer,
            kv_stage,
            account_cap,
        } = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with,
            cache_layers: rows.rows(),
            kv_in_host,
            streams,
            budget,
            whole_on_one_card: true,
            rank_of_a_group: false,
            weights_stream: false,
            sequences,
            stage_sets,
        })?;
        let engine = Self {
            program: ProgramPart::Gemma4(Box::new(Gemma4Part {
                weights,
                metadata,
                table_part: (part.offset, table_in_host),
                engine: None,
                pending: Vec::new(),
            })),
            stage: None,
            tensor: None,
            sharded: false,
            pipeline: None,
            pass_mode: None,
            // (the Bielik plan's figures: a Gemma 4 program reads none of them)
            rms_epsilon_bits: 0,
            feed_forward: 0,
            query_heads: 0,
            heads: DenseHeads::WHOLE,
            streams: 0,
            opened_with: context.opened_with(),
            weight_bytes: arena_bytes,
            block_table,
            pool: tenta_pool_runtime::SeatPool::cut(
                tenta_cache::kv_table::KvTable::Whole(map),
                kv_extents,
                sequences,
                account_cap,
                &crate::kernels::schedule::arena_geometry(&key_cache, &value_cache, kv_extents),
            ),
            fitted_from,
            pool_asked: pool,
            fitted_to,
            key_cache,
            cache: streams,
            value_cache,
            tokens: 0,
            dispatch_count: 0,
            omission: StageOmission::default(),
            packed_runs: Vec::new(),
            rehearse_next: false,
            parked: Vec::new(),
            transfer,
            kv_stage,
            importing: None,
            moving_seats: Vec::new(),
            parked_limit: 0,
            runner,
            geometry,
            sequences,
            active_sequence: Seat::admitted(0),
            pool_ledger,
        };
        Ok(engine)
    }

    /// **Makes Gemma 4's program resident** once its weights are written ([`Self::load_weights`]): the program reads
    /// the arena where the placement put it (the table's part in host memory where it left the card) and copies
    /// `constants` (the image's constants span) to the card.
    ///
    /// # Errors
    ///
    /// An engine running another program, weights not written, or the program's own refusal.
    pub(crate) fn make_gemma4_resident(&mut self, constants: &[u8]) -> io::Result<()> {
        let context = self.runner.context().clone();
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no Gemma 4 program",
            ));
        };
        let (table_offset, table_in_host) = part.table_part;
        let arena_bytes = self.weight_bytes;
        let card = part.weights.region(0)?;
        let weights = if table_in_host {
            Gemma4Weights {
                card,
                card_bytes: table_offset,
                table: Some((
                    part.weights.region(table_offset)?,
                    arena_bytes - table_offset,
                )),
            }
        } else {
            Gemma4Weights {
                card,
                card_bytes: arena_bytes,
                table: None,
            }
        };
        part.engine = Some(Gemma4Engine::new(
            &context,
            &part.metadata,
            weights,
            constants,
            self.geometry.positions(),
        )?);
        Ok(())
    }

    /// **One step of Gemma 4's program over this engine's seats**: each run `(seat, tokens, first, logits)` writes
    /// `tokens` at positions `first ..` of its seat and answers the rows `logits` reads (none, its last, every one). The pass's room is made and each seat's row mapped by the
    /// engine's own roads ([`Self::ready_rows`], `row_for`: the write's word, the card's room, a staged seat's stage
    /// row) before the program reads the rows it names; the logits of each run that asks for them come back in order.
    ///
    /// **A staged seat** (decision 8: the one request past the card and the host store) reads its blocks on the disk
    /// tier through the stage window: its row names them as the window's slots (`staged_or`), and every wave of the
    /// step is published as a staged pass (`kv_stage::StagedReads::run`), each row of the pool a load read into its set
    /// before its first reader and handed on after its last, by the one rule of `kv_stage::stage_marks`.
    ///
    /// # Errors
    ///
    /// An engine running another program or not yet resident, a seat named twice, the pool's refusal (an ordinary
    /// `BUSY` where it is short of room), or the program's.
    pub(crate) fn gemma4_step(
        &mut self,
        runs: &[(Seat, &[u32], usize, RowsRead)],
    ) -> io::Result<Vec<Option<Vec<f32>>>> {
        self.gemma4_step_drawn(runs, &[]).map(|(rows, _)| rows)
    }

    /// **[`Self::gemma4_step`] with each row read answered as `draws` says** (`Gemma4Engine::step_drawn`): a row picked
    /// on the card answers no logits; the picks come back in the rows' order.
    fn gemma4_step_drawn(
        &mut self,
        runs: &[(Seat, &[u32], usize, RowsRead)],
        draws: &[RowDraw],
    ) -> io::Result<StepAnswers> {
        let stepped = self.gemma4_prepare(runs)?;
        let view = self.gemma4_view();
        // the staged seat's blocks on the tier, where its row was written through the window: the step's waves read them
        let mut staged = match self
            .kv_stage
            .as_mut()
            .and_then(crate::kernels::schedule::kv_stage::KvStage::take_pass)
        {
            Some(tier) => {
                let reads = self.transfer.stage_reads(self.key_cache.len())?;
                let stage = self
                    .kv_stage
                    .as_mut()
                    .ok_or_else(|| io::Error::other("a staged pass with no stage"))?;
                Some(crate::kernels::schedule::kv_stage::StagedReads {
                    stage,
                    reads,
                    runs: tier,
                })
            }
            None => None,
        };
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Err(io::Error::other("the Gemma 4 program left this engine"));
        };
        let engine = part
            .engine
            .as_mut()
            .ok_or_else(|| io::Error::other("the Gemma 4 program left this engine"))?;
        let answered = engine.step_drawn(&view, &stepped, staged.as_mut(), draws)?;
        // the pass ran: a rise of its seats is owed no more step
        let seats: Vec<usize> = runs.iter().map(|(seat, ..)| seat.index()).collect();
        self.pool.note_stepped(&seats);
        Ok(answered)
    }

    /// **The pool as Gemma 4's program reads it**: the engine's arenas, a row a position.
    fn gemma4_view(&self) -> Gemma4PoolView {
        Gemma4PoolView {
            keys: self.key_cache.iter().map(CacheArena::va).collect(),
            values: self.value_cache.iter().map(CacheArena::va).collect(),
            row_bytes: (self.geometry.row_elements() * 2) as u64,
        }
    }

    /// **[`Self::gemma4_step_drawn`]'s preparation of `runs`**: each seat's blocks before this step maps anything,
    /// the pass's room made and every row mapped through its reach, then each run as the program reads it.
    fn gemma4_prepare<'t>(
        &mut self,
        runs: &[(Seat, &'t [u32], usize, RowsRead)],
    ) -> io::Result<Vec<Gemma4Run<'t>>> {
        if !matches!(&self.program, ProgramPart::Gemma4(part) if part.engine.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no resident Gemma 4 program",
            ));
        }
        // **what each seat holds before this step maps anything**: its mapped blocks' positions, so a run that starts
        // past them is refused by the program and never reads a block no step wrote
        let held: Vec<usize> = runs
            .iter()
            .map(|&(seat, ..)| {
                self.pool
                    .table
                    .held(seat.index())
                    .map(|blocks| blocks * KV_BLOCK_POSITIONS)
                    .map_err(io::Error::other)
            })
            .collect::<io::Result<_>>()?;
        // refused before a block is mapped, so a refused run leaves its seat holding what it held
        if runs
            .iter()
            .zip(&held)
            .any(|(&(_, _, first, _), &held)| first > held)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a Gemma 4 run starting past what its seat holds",
            ));
        }
        let ready: Vec<(Seat, usize, usize)> = runs
            .iter()
            .map(|&(seat, tokens, first, _)| (seat, first, first + tokens.len()))
            .collect();
        self.ready_rows(&ready)?;
        let mut stepped = Vec::with_capacity(runs.len());
        for (&(seat, tokens, first, logits), held) in runs.iter().zip(held) {
            let row = self.row_for(seat, Claim::stage(first, tokens.len()))?;
            stepped.push(Gemma4Run {
                table: row.0,
                held,
                mapped: first + tokens.len(),
                tokens,
                first,
                logits,
            });
        }
        Ok(stepped)
    }

    /// **Queues a decode step of Gemma 4's program behind the chained passes on the card** (ABI 44 group 41; its sampled
    /// rows ABI 70's): `tokens[i]` on `streams[i]`, whose `sources[i]` is the row of the pass before it whose pick the
    /// row reads, or `CHAIN_SOURCE_NONE` for its own token, picked by `draws[i]` (greedy, or sampled under its
    /// parameters); the admission and the preparation of [`Self::gemma4_decode_drawn`], then the program's pass left
    /// on the card ([`Gemma4Engine::chained_submit`]). A pass that
    /// makes room on the card (a block filled back or spilled), or reads the staged seat's tier, is not chained: it
    /// waits for an ordinary step.
    ///
    /// # Errors
    /// [`ChainRefused::Refused`] with nothing on the card (an ordinary `BUSY` among them), or
    /// [`ChainRefused::Failed`] when the submission failed.
    pub(crate) fn gemma4_chained_submit(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        sources: &[u32],
        draws: &[crate::kernels::gemma4::RowDraw],
    ) -> Result<(), crate::kernels::schedule::ChainRefused> {
        use crate::kernels::schedule::ChainRefused;
        let busy = |reason: &str| {
            ChainRefused::Refused(io::Error::new(
                io::ErrorKind::ResourceBusy,
                reason.to_owned(),
            ))
        };
        if tokens.len() != streams.len()
            || sources.len() != streams.len()
            || draws.len() != streams.len()
            || tokens.is_empty()
        {
            return Err(ChainRefused::Refused(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a chained step carries one token, one stream, one source and one draw a row",
            )));
        }
        if let Some(staged) = self.pool.table.staged_region()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Err(busy("a staged seat's step reads the disk tier"));
        }
        let rows: Vec<(usize, usize, usize)> = streams
            .iter()
            .map(|stream| {
                let position = stream.position as usize;
                (stream.region as usize, position, position + 1)
            })
            .collect();
        if self.pass_takes_room(&rows) {
            return Err(busy("a step that makes its room on the card"));
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)
                .map_err(ChainRefused::Refused)?;
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = tokens
            .iter()
            .zip(streams)
            .map(|(token, stream)| {
                (
                    Seat::admitted(stream.region as usize),
                    std::slice::from_ref(token),
                    stream.position as usize,
                    RowsRead::Last,
                )
            })
            .collect();
        let stepped = self.gemma4_prepare(&runs).map_err(ChainRefused::Refused)?;
        if self
            .kv_stage
            .as_mut()
            .and_then(crate::kernels::schedule::kv_stage::KvStage::take_pass)
            .is_some()
        {
            return Err(busy("a staged seat's step reads the disk tier"));
        }
        let view = self.gemma4_view();
        let engine = self.gemma4_engine().map_err(ChainRefused::Refused)?;
        engine.chained_submit(&view, &stepped, sources, draws)?;
        let seats: Vec<usize> = streams
            .iter()
            .map(|stream| stream.region as usize)
            .collect();
        self.pool.note_stepped(&seats);
        Ok(())
    }

    /// **Waits for the oldest chained pass of Gemma 4's program and reads its picks** ([`Gemma4Engine::complete_chained`]).
    ///
    /// # Errors
    /// No program, no pass on the card, a wait that fails, or a pick that does not name its word.
    pub(crate) fn gemma4_complete_chained(
        &mut self,
    ) -> io::Result<(Vec<crate::kernels::gemma4::Picked>, Duration)> {
        self.gemma4_engine()?.complete_chained()
    }

    /// **The chained passes of Gemma 4's program on the card**: none for an engine that runs another program.
    pub(crate) fn gemma4_chained_in_flight(&self) -> usize {
        match &self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_ref()
                .map_or(0, Gemma4Engine::chained_in_flight),
            _ => 0,
        }
    }

    /// **Whether the chained pass at `at` of Gemma 4's program has completed** ([`Gemma4Engine::chained_done`]).
    ///
    /// # Errors
    /// A signal that cannot be read.
    pub(crate) fn gemma4_chained_done(&self, at: usize) -> io::Result<bool> {
        match &self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_ref()
                .map_or(Ok(true), |engine| engine.chained_done(at)),
            _ => Ok(true),
        }
    }

    /// The resident Gemma 4 program of this engine.
    fn gemma4_engine(&mut self) -> io::Result<&mut Gemma4Engine> {
        match &mut self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_mut()
                .ok_or_else(|| io::Error::other("the Gemma 4 program left this engine")),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no resident Gemma 4 program",
            )),
        }
    }

    /// **Whether this engine runs Gemma 4's program**: the dense entry points the plugin steps through answer by it.
    pub(crate) const fn runs_gemma4(&self) -> bool {
        matches!(self.program, ProgramPart::Gemma4(_))
    }

    /// **[`Self::prefill_span`] for Gemma 4**: the prompt `tokens` at `base` of the selected seat as one step of the
    /// program (it runs a prompt of any length in its own waves), no written block of a published prefix overwritten,
    /// the last row answered where `decide` asks for it.
    pub(super) fn gemma4_prefill_span(
        &mut self,
        tokens: &[u32],
        base: usize,
        decide: bool,
    ) -> io::Result<(Option<Vec<f32>>, Duration)> {
        let seat = self.active_sequence;
        self.admit_unfrozen(seat.index(), base)?;
        let began = std::time::Instant::now();
        let read = if decide {
            RowsRead::Last
        } else {
            RowsRead::None
        };
        let mut rows = self.gemma4_step(&[(seat, tokens, base, read)])?;
        Ok((rows.pop().flatten(), began.elapsed()))
    }

    /// **[`Self::decode_step_logits_into`] for Gemma 4**: one token at `position` of the selected seat, its row into
    /// `into`.
    pub(super) fn gemma4_decode_into(
        &mut self,
        token: u32,
        position: usize,
        into: &mut [f32],
    ) -> io::Result<Duration> {
        let seat = self.active_sequence;
        self.admit_unfrozen(seat.index(), position)?;
        let began = std::time::Instant::now();
        let row = self
            .gemma4_step(&[(seat, std::slice::from_ref(&token), position, RowsRead::Last)])?
            .pop()
            .flatten()
            .ok_or_else(|| io::Error::other("a Gemma 4 decode answered no row"))?;
        if row.len() != into.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a row destination that is not one vocabulary wide",
            ));
        }
        into.copy_from_slice(&row);
        Ok(began.elapsed())
    }

    /// **[`Self::decode_batch`] for Gemma 4**: one token a stream, each at its own seat and position, as one step of
    /// the program; the rows wait for the batched head's readers ([`Self::gemma4_take_rows`]).
    pub(super) fn gemma4_decode_batch(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        let began = std::time::Instant::now();
        self.gemma4_decode_drawn(tokens, streams, &[])?;
        Ok(began.elapsed())
    }

    /// **[`Self::gemma4_decode_batch`] with each stream's row answered as `draws` says** (one a stream; none answers
    /// every row whole): the rows answered whole wait for the batched head's readers ([`Self::gemma4_take_rows`]), the
    /// picks made on the card come back in the streams' order.
    pub(crate) fn gemma4_decode_drawn(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        draws: &[RowDraw],
    ) -> io::Result<Vec<Picked>> {
        if tokens.len() != streams.len() || tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched decode of one token a stream",
            ));
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)?;
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = tokens
            .iter()
            .zip(streams)
            .map(|(token, stream)| {
                (
                    Seat::admitted(stream.region as usize),
                    std::slice::from_ref(token),
                    stream.position as usize,
                    RowsRead::Last,
                )
            })
            .collect();
        let (rows, picked) = self.gemma4_step_drawn(&runs, draws)?;
        self.gemma4_hold_rows(rows, draws, tokens.len())?;
        Ok(picked)
    }

    /// **Holds the rows a step answered whole for the batched head's readers**: every row read where `draws` is empty,
    /// else one a [`RowDraw::Row`], each one vocabulary wide.
    fn gemma4_hold_rows(
        &mut self,
        answered: Vec<Option<Vec<f32>>>,
        draws: &[RowDraw],
        read: usize,
    ) -> io::Result<()> {
        let vocabulary = self.vocabulary();
        let whole = if draws.is_empty() {
            read
        } else {
            draws.iter().filter(|draw| **draw == RowDraw::Row).count()
        };
        let flat: Vec<f32> = answered.into_iter().flatten().flatten().collect();
        if flat.len() != whole * vocabulary {
            return Err(io::Error::other(
                "a Gemma 4 step answered rows that are not one vocabulary a row answered whole",
            ));
        }
        let rows = flat
            .chunks_exact(vocabulary.max(1))
            .map(<[f32]>::to_vec)
            .collect();
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.pending = rows;
        }
        Ok(())
    }

    /// **[`Self::verify_rows`] for Gemma 4**: the flattened streams (a token a stream, each run's in its positions'
    /// order) read back as runs, one a seat, and stepped as one step of the program with every row's logits read; the
    /// rows wait for the batched head's readers in the streams' order, each the bits its token answers as a step of its
    /// own.
    pub(super) fn gemma4_verify(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        let began = std::time::Instant::now();
        self.gemma4_verify_drawn(tokens, streams, &[])?;
        Ok(began.elapsed())
    }

    /// **[`Self::gemma4_verify`] with each stream's row answered as `draws` says** (one a stream; none answers every
    /// row whole), as [`Self::gemma4_decode_drawn`] answers them.
    pub(crate) fn gemma4_verify_drawn(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        draws: &[RowDraw],
    ) -> io::Result<Vec<Picked>> {
        if tokens.len() != streams.len() || tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a verify pass of one token a stream",
            ));
        }
        // each run: (seat, its first stream, its tokens)
        let mut spans: Vec<(u32, usize, usize)> = Vec::new();
        for (index, stream) in streams.iter().enumerate() {
            match spans.last_mut() {
                Some((region, start, count))
                    if *region == stream.region
                        && streams[*start].position as usize + *count
                            == stream.position as usize =>
                {
                    *count += 1;
                }
                _ => spans.push((stream.region, index, 1)),
            }
        }
        // **a staged seat verifies no run** (decision 8 of ADR-0069's amendment of 2026-11-23, every engine's rule):
        // answered as the verify word's ordinary wait, which a host reads as a plain round, with nothing mapped or
        // dispatched
        if let Some(staged) = self.pool.table.staged_region()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                crate::kernels::schedule::staged_seat_verifies_no_run(staged),
            ));
        }
        for (region, start, _) in &spans {
            self.admit_unfrozen(*region as usize, streams[*start].position as usize)?;
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = spans
            .iter()
            .map(|(region, start, count)| {
                (
                    Seat::admitted(*region as usize),
                    &tokens[*start..*start + *count],
                    streams[*start].position as usize,
                    RowsRead::Every,
                )
            })
            .collect();
        let (rows, picked) = self.gemma4_step_drawn(&runs, draws)?;
        self.gemma4_hold_rows(rows, draws, tokens.len())?;
        Ok(picked)
    }

    /// **The rows the last batched decode or verify pass answered**, taken once: the batched head's readers for Gemma 4.
    pub(crate) fn gemma4_take_rows(&mut self) -> io::Result<Vec<Vec<f32>>> {
        match &mut self.program {
            ProgramPart::Gemma4(part) if !part.pending.is_empty() => {
                Ok(std::mem::take(&mut part.pending))
            }
            _ => Err(io::Error::other(
                "the batched head of a Gemma 4 program read before a batched decode answered",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    /// **A Gemma 4 step over the staged seat reads the tier through the stage window in that order**: the room road and
    /// the rows (whose staged row is written through the window, `staged_or`) first, the pass's tier runs taken after
    /// them, and the program's step handed the reads, its pool readers each naming the row it reads (a load of
    /// `kv_stage::stage_marks`). The bits against a resident run are the card test's
    /// (`dense_disk_tier_card_tests::a_gemma4_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows`).
    ///
    /// **Mutation caught:** the tier's runs taken before the rows are mapped (a stale or missing staged row), the step
    /// handed no reads, or any pool reader, not only the first of a kernel, that names no row (an ungated read of the
    /// window): a dispatch handed the pool's address by a plain push, or the key/value write or the attention pushed
    /// plainly anywhere.
    #[test]
    fn a_gemma4_step_over_the_staged_seat_reads_the_tier_after_its_rows_are_mapped() {
        let source = include_str!("gemma4_program.rs");
        let body = |name: &str| {
            source
                .split_once(name)
                .unwrap_or_else(|| panic!("{name}"))
                .1
                .split_once("\n    }\n")
                .expect("the function's end")
                .0
        };
        // the rows are made ready and mapped by the preparation, which the step asks before it takes the tier's runs
        let prepare = body("fn gemma4_prepare<'t>(");
        let ready = prepare.find("self.ready_rows(&ready)?").expect("the room");
        let mapped = prepare.find("self.row_for(seat,").expect("the rows");
        assert!(ready < mapped);
        let step = body("fn gemma4_step_drawn(");
        let at = |needle: &str| step.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let prepared = at("self.gemma4_prepare(runs)?");
        let taken = at("KvStage::take_pass");
        let dispatched = at("engine.step_drawn(&view, &stepped, staged.as_mut(), draws)");
        assert!(prepared < taken && taken < dispatched);
        let program = include_str!("../gemma4.rs");
        // (the program's own tests are no dispatch of a step)
        // (whitespace collapsed and a method chain's breaks joined: `self.runner .push_reading(` is the push)
        let program = program
            .split("\n#[cfg(test)]\nmod ")
            .next()
            .expect("the program")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace(" .", ".");
        let program = program.as_str();
        let pushes = [
            "self.runner.push_reading(",
            "self.runner.push(",
            "self.push(",
        ];
        let next_push = |from: usize| {
            pushes
                .iter()
                .filter_map(|push| program[from..].find(push).map(|at| (from + at, *push)))
                .min()
                .expect("a push after the pool's address")
        };
        let call = |at: usize| program[at..].split(")?;").next().expect("the call");
        // **every dispatch that is handed the pool's address names the row it reads**: each use of a
        // name bound from `pool.place(...)` is followed by a reading push that names that place's row
        let mut uses = 0;
        for bound in program.match_indices("= pool.place(").map(|(at, _)| at) {
            let name = program[..bound]
                .trim_end()
                .rsplit(' ')
                .next()
                .expect("the name");
            let place = program[bound..]
                .split_once("pool.place(")
                .and_then(|(_, rest)| rest.split_once(')'))
                .expect("the place")
                .0;
            let after = bound + program[bound..].find(';').expect("the binding's end");
            for (at, _) in program[after..].match_indices(name) {
                let (push_at, push) = next_push(after + at);
                assert!(
                    push.starts_with("self.runner.push_reading"),
                    "the use at byte {}",
                    after + at
                );
                assert!(
                    call(push_at).contains(&format!("{place}.row")),
                    "the reading push at byte {push_at} names {place}.row"
                );
                uses += 1;
            }
        }
        assert!(
            uses >= 2,
            "the key and value norms and the attention reach the pool"
        );
        // the pool-reading kernels are pushed by the reading push alone, every time
        // (the attention's program is the layer's shape's, chosen once at the load, a shape no program holds refused
        // there, and pushed by the reading push)
        let flat = program.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(flat.matches("Gemma4Kernel::AttentionTiled").count(), 0);
        assert_eq!(flat.matches("tiled_attention(TiledShape {").count(), 1);
        assert!(flat.contains(
            "let attention = layer_attention(block, row, rows.row_elements()).ok_or_else(|| refused(TILED_SHAPE_REFUSED))?;"
        ));
        assert!(flat.contains("(layer.kv_heads, layer.values_from_keys, layer.attention)"));
        assert_eq!(flat.matches("push_reading( attention,").count(), 1);
        assert!(flat.contains("self.runner.push_reading( attention,"));
        // (the norms that write the pool, the key's and the value's, chained with the query's in one dispatch gated
        // on the load)
        assert!(flat.contains(
            "NormArguments::chained(&[keys, values, queries]).map_err(argument)?; \
             self.runner.push_reading(Gemma4Kernel::Norm, workgroups, &chain, place.row)?;"
        ));
        // and the runner's plain push is reached only through the program's one wrapper
        assert_eq!(program.matches("self.runner.push(").count(), 1);
    }
}
