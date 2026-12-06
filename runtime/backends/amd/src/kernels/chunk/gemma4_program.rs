// =============================================================================
// File: gemma4_program.rs
// Description: Gemma 4's text program as a program of AMD's dense engine (the owner's order of 2026-12-02: kind 16 is a dense model like the others, not a side engine): its constructor cuts the engine's one pool over the model's KvRows, places its weights arena with the per-layer token table first to leave the card (place_gather_part), and steps the program over the engine's seats, rows and roads.
// Example: let engine = NativePrefillEngine::with_gemma4(metadata, 256, extent, WeightsOnCard::Fit, 0, Some(card), budget)?;
// =============================================================================

use super::*;
use crate::kernels::gemma4::{
    GEMMA4_WAVE_ROWS, Gemma4Engine, Gemma4PoolView, Gemma4Run, Gemma4Weights, Picked, RowDraw,
    StepAnswers, gemma4_lanes,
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
    /// **The marks of each chained pass on the card**, oldest first, each taken at the pass's submit (a mark is its
    /// request's: a seat released or cut below it meanwhile makes it stale), committed once the chain has drained
    /// ([`NativePrefillEngine::gemma4_complete_chained`]).
    pub(super) chained_runs: std::collections::VecDeque<Vec<tenta_pool_runtime::LaneMark>>,
    /// **A ring's drop that failed after its pass's effect** (decision 3): the pass's answers stood, and every later step
    /// is refused by name before any effect, since the card's table rows may no longer be the host's.
    pub(super) ring_fault: Option<String>,
    /// **One a seat: its chained passes since its rings last dropped** (ADR-0069 amendment of 2026-12-05, decision 4):
    /// a seat with a ring refuses its chain at [`GEMMA4_RING_CHAIN`].
    pub(super) chained_since_drop: Vec<usize>,
    /// **The pool's lanes as an image names them** (ADR-0013 amendment of 2026-12-05, ring images): one a lane, its
    /// window (zero for full attention), its first layer row and its rows; empty for a pool of one lane.
    pub(super) image_lanes: Vec<(u32, u32, u32)>,
}

/// **The refusal of a ring pool whose prompt word is not one piece of a wave** (ADR-0069 amendment of 2026-12-05,
/// decision 4): `W` is the policy's prompt chunk, the rows of one seat's word the host cuts (a mixed pass's riders are
/// other seats); a ring is cut for it, so it lies between a chain's rows and one wave's.
pub(crate) const GEMMA4_RING_WORD_REFUSED: &str = "a Gemma 4 pool of ring lanes is cut for a prompt word of one seat \
     from a chain's rows to one wave's (ADR-0069 amendment of 2026-12-05, decision 4)";

/// **The chained steps a seat with a ring runs before its chain is drained** (`C` of the amendment's decision 4: one
/// block): a head drops only at a commit with no chained pass in flight, so a ring grows by at most `C` rows between
/// drops, whatever the length of the response.
pub(crate) const GEMMA4_RING_CHAIN: usize = 16;

/// **How Gemma 4's programs address a pool block** (2026-12-06): its tiled attention (`attention_flash_wide`'s `far`
/// tile) and its pool write (`norm_pool`) form a block's bytes in 64 bits, so its pool reaches the table's ceiling. A
/// lane block of the 12B is 64 KiB and of the 31B 128 KiB, so a 32-bit offset wraps at 65,536 and 32,768 blocks: the
/// 12B's rings read another seat's keys past it. `the_programs_address_a_pool_as_gemma4_block_offset_says` holds this
/// word to the programs' own code.
pub(crate) const GEMMA4_BLOCK_OFFSET: BlockOffset = BlockOffset::Bits64;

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

/// **`W` of a pool of `lanes` lanes cut for the host's prompt word of `word_rows` rows** (decision 4): the word itself
/// where it lies from a chain's rows to one wave's ([`GEMMA4_RING_WORD_REFUSED`] otherwise); one lane holds no ring and
/// takes any word.
fn ring_word_rows(lanes: usize, word_rows: usize) -> io::Result<usize> {
    if lanes > 1 && !(GEMMA4_RING_CHAIN..=GEMMA4_WAVE_ROWS).contains(&word_rows) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{GEMMA4_RING_WORD_REFUSED}: {word_rows} rows"),
        ));
    }
    Ok(word_rows)
}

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
        word_rows: usize,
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
        // **the pool's lanes** (ADR-0069 amendment of 2026-12-05): a seat of `L` lanes is `L` regions of the table, an
        // arena a lane's slot; one lane of every row while the rings are off, the pool before the lanes
        let lanes = gemma4_lanes(&rows);
        // **`W` is the host's prompt word** (decision 4, the policy's chunk, the one composition the host's figures read):
        // a ring cut for it holds a word of one seat whole
        let word_rows = ring_word_rows(lanes.lanes().len(), word_rows)?;
        let image_lanes = image_lanes_of(&lanes)?;
        let regions = sequences
            .checked_mul(lanes.lanes().len())
            .ok_or_else(|| io::Error::other("a Gemma 4 pool's regions past the address space"))?;
        // (a pool of ring lanes cuts its host store and its disk tier as one lane does: the shared roads read a seat by
        // its lanes, `SeatLanes::lane_regions`, the table stages a seat's full lanes together and a staged pass reads
        // them through one window, `kv_stage::staged_rows_of`)
        let geometry = dense_geometry_of(regions, positions, rows.row_elements())?;
        let most = geometry
            .whole_blocks()
            .map_err(io::Error::other)?
            .min(GEMMA4_BLOCK_OFFSET.addressable_blocks(&[]))
            .saturating_mul(KV_BLOCK_POSITIONS);
        let asked = pool;
        let pool = lane_pool(pool, lanes.lanes().len(), most)?;
        // **a cap is said** (the review of the ring switch's fixes): the bytes past the table's reach serve no claim
        if let (KvPoolSize::Positions(asked), KvPoolSize::Positions(cut)) = (asked, pool)
            && asked.saturating_mul(lanes.lanes().len()) > cut
        {
            eprintln!(
                "tenta-backend-amd gemma4_lane_pool asked_positions={asked} lanes={} lane_positions={cut} \
                 capped_at_table_blocks={}",
                lanes.lanes().len(),
                cut / KV_BLOCK_POSITIONS
            );
        }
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
                cache_layers: lanes.width(),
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
            Some(_) => Some(rows.stage_sets(&lanes).ok_or_else(|| {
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
            mut kv_stage,
            account_cap,
        } = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with,
            cache_layers: lanes.width(),
            kv_in_host,
            streams,
            budget,
            whole_on_one_card: true,
            rank_of_a_group: false,
            weights_stream: false,
            sequences: regions,
            stage_sets,
            block_offset: GEMMA4_BLOCK_OFFSET,
        })?;
        // (a staged seat's rows: one a full lane, the lanes staged together)
        if let Some(stage) = kv_stage.as_mut() {
            let full = lanes
                .lanes()
                .iter()
                .filter(|lane| lane.window.is_none())
                .count();
            stage.hold_rows(context, full)?;
        }
        let mut seat_pool = tenta_pool_runtime::SeatPool::cut(
            tenta_cache::kv_table::KvTable::Whole(map),
            kv_extents,
            regions,
            account_cap,
            &crate::kernels::schedule::arena_geometry(&key_cache, &value_cache, kv_extents),
        );
        let seat_lanes =
            tenta_pool_runtime::SeatLanes::of(&lanes, KV_BLOCK_POSITIONS, sequences, word_rows)
                .ok_or_else(|| io::Error::other("a Gemma 4 pool's lanes"))?;
        if let tenta_cache::kv_table::KvTable::Whole(table) = &mut seat_pool.table {
            seat_lanes.hold_rings(table).map_err(io::Error::other)?;
        }
        seat_pool.lay_lanes(seat_lanes).map_err(io::Error::other)?;
        let engine = Self {
            program: ProgramPart::Gemma4(Box::new(Gemma4Part {
                weights,
                metadata,
                table_part: (part.offset, table_in_host),
                engine: None,
                pending: Vec::new(),
                chained_runs: std::collections::VecDeque::new(),
                ring_fault: None,
                image_lanes,
                chained_since_drop: vec![0; sequences],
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
            pool: seat_pool,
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
        // **the pass's marks, taken before it runs** (decision 3: a mark is its request's; one the pass does not commit
        // is dropped with it)
        let marks = self.take_marks(runs.iter().map(|&(seat, tokens, first, read)| {
            (seat.index(), next_pass_first(first, tokens.len(), read))
        }));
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
        let seats: Vec<usize> = runs
            .iter()
            .flat_map(|(seat, ..)| self.lane_regions(seat.index()))
            .collect();
        self.pool.note_stepped(&seats);
        // **the pass committed: its seats' rings drop below what it read** (decision 3): the program refuses a step while
        // a chained pass is on the card (`Gemma4Engine::step_drawn`), so no pass in flight reads a row a drop moves
        self.drop_after_effect(marks);
        Ok(answered)
    }

    /// **The regions of `seat`'s lanes**, in lane order (the seat itself on a pool of one lane).
    pub(super) fn lane_regions(&self, seat: usize) -> Vec<usize> {
        (0..self.pool.lanes.lanes())
            .map(|lane| self.pool.lanes.region(seat, lane))
            .collect()
    }

    /// **The marks of a pass's runs `(seat, next)`**, `next` the first row of the pass after it ([`next_pass_first`];
    /// decision 3: no pass after it reads below the tile of that row less the window), taken as the pass is put to the
    /// card; none on a pool of one lane.
    pub(super) fn take_marks(
        &mut self,
        runs: impl Iterator<Item = (usize, usize)>,
    ) -> Vec<tenta_pool_runtime::LaneMark> {
        if self.pool.lanes.lanes() == 1 {
            return Vec::new();
        }
        runs.map(|(seat, first)| self.pool.lanes.mark(seat, first, first))
            .collect()
    }

    /// **Drops the rings of passes that ran to their marks** (`SeatLanes::commit_marks`: a stale mark drops nothing and
    /// refuses nothing), each moved row sent to the card's table. Called only where no chained pass is on the card, so
    /// no pass in flight reads a row a drop moves, and after the passes' effects: a failure is kept as the engine's ring
    /// fault, which refuses every later step by name ([`Self::gemma4_prepare`]), and never takes the passes' answers.
    pub(super) fn drop_after_effect(&mut self, marks: Vec<tenta_pool_runtime::LaneMark>) {
        if marks.is_empty() {
            return;
        }
        let seats: Vec<usize> = marks
            .iter()
            .map(tenta_pool_runtime::LaneMark::seat)
            .collect();
        let dropped = (|| -> io::Result<()> {
            let (rows, _freed) = {
                let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
                let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                    return Err(Self::not_one_table());
                };
                lanes.commit_marks(table, marks).map_err(io::Error::other)?
            };
            for row in rows {
                let region = row.region();
                let _ = self.send_row(region, row)?;
            }
            Ok(())
        })();
        if let ProgramPart::Gemma4(part) = &mut self.program {
            for seat in seats {
                if let Some(count) = part.chained_since_drop.get_mut(seat) {
                    *count = 0;
                }
            }
            if let Err(error) = dropped {
                eprintln!("tenta-backend-amd gemma4_ring_fault {error}");
                part.ring_fault.get_or_insert(error.to_string());
            }
        }
    }

    /// **The table rows of each of `seat`'s lanes a pass reads through `positions`**, each lane mapped through its own
    /// positions from its head (`SeatLanes::map_and_rows`) and its row sent, answered as the address the program reads
    /// position `p` at entry `p / 16` from: the lane's row based its origin's entries before it. A pool of one lane
    /// maps its seat's row as every other program does ([`Self::row_for`]).
    pub(super) fn lane_tables(
        &mut self,
        seat: Seat,
        first: usize,
        positions: usize,
    ) -> io::Result<Vec<u64>> {
        if self.pool.lanes.lanes() == 1 {
            return Ok(vec![
                self.row_for(seat, Claim::stage(first, positions - first))?
                    .0,
            ]);
        }
        let index = seat.index();
        if index >= self.sequences {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a stage names a cache region this engine does not hold",
            ));
        }
        let short: usize = (0..self.pool.lanes.lanes())
            .map(|lane| {
                let region = self.pool.lanes.region(index, lane);
                let from = self.pool.lanes.origin(index, lane) * KV_BLOCK_POSITIONS;
                self.blocks_short_of(region, positions.saturating_sub(from))
            })
            .sum();
        if short > 0 && self.pool.extents.is_some() {
            let _ = self.back_on_demand(short)?;
        }
        let mapped = {
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(Self::not_one_table());
            };
            lanes.map_and_rows(table, index, positions)
        };
        let rows = match mapped {
            Ok(rows) => rows,
            Err(refusal) => {
                let region = self.pool.lanes.region(index, 0);
                return Err(self.mapping_refusal(region, positions, refusal));
            }
        };
        let changed = rows.iter().any(|row| row.to_send().is_some());
        let mut tables = Vec::with_capacity(rows.len());
        for (lane, row) in rows.into_iter().enumerate() {
            let region = self.pool.lanes.region(index, lane);
            let origin = self.pool.lanes.origin(index, lane) as u64;
            let address = self.send_row(region, row)?.0;
            tables.push(address - origin * 4);
        }
        // **a staged seat's full lanes read their rows through the staged table** (the dense engine's rule,
        // `staged_or`, over every full lane at once: their tier blocks share the window); its rings, never staged,
        // keep their mapped rows, and any other seat every row
        let full: Vec<usize> = (0..self.pool.lanes.lanes())
            .filter(|lane| self.pool.lanes.window(*lane).is_none())
            .collect();
        let regions: Vec<usize> = full
            .iter()
            .map(|lane| self.pool.lanes.region(index, *lane))
            .collect();
        if let Some(stage) = self.kv_stage.as_mut()
            && !regions.is_empty()
            && regions
                .iter()
                .all(|region| self.pool.table.is_staged(*region))
        {
            let staged = match (changed, stage.kept_rows()) {
                (false, Some(kept)) if kept.len() == regions.len() => Some(kept),
                _ => crate::kernels::schedule::kv_stage::staged_rows_of(
                    &self.pool.table,
                    self.transfer.stage_window(),
                    Some(stage),
                    &regions,
                )?,
            };
            for (lane, row) in full.iter().zip(staged.into_iter().flatten()) {
                let origin = self.pool.lanes.origin(index, *lane) as u64;
                tables[*lane] = row.0 - origin * 4;
            }
        }
        Ok(tables)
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
        // **a ring's drop that failed after its pass refuses every later step**, before any effect
        if let ProgramPart::Gemma4(part) = &self.program
            && let Some(fault) = &part.ring_fault
        {
            return Err(io::Error::other(format!(
                "a ring's head did not drop after a pass that ran, so the card's table rows may not be the host's: {fault}"
            )));
        }
        // **what each seat holds before this step maps anything**: its mapped blocks' positions, so a run that starts
        // past them is refused by the program and never reads a block no step wrote
        let held: Vec<usize> = runs
            .iter()
            .map(|&(seat, ..)| {
                self.table()
                    .and_then(|table| {
                        self.pool
                            .lanes
                            .held_end(table, seat.index())
                            .map_err(io::Error::other)
                    })
                    .map(|blocks| blocks * KV_BLOCK_POSITIONS)
            })
            .collect::<io::Result<_>>()?;
        // **a seat of ring lanes steps only where its rings hold the window it reads** (decision 6), and a run of it
        // writes at most the rows its rings are bound for (decision 4)
        if self.pool.lanes.lanes() > 1 {
            for &(seat, tokens, first, _) in runs {
                if !self.pool.lanes.stands_at(seat.index(), first) {
                    return Err(crate::kernels::schedule::step_refused(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "a Gemma 4 step of seat {} at {first} reads a window its rings dropped",
                            seat.index()
                        ),
                    )));
                }
                if tokens.len() > self.pool.lanes.word_rows() {
                    return Err(crate::kernels::schedule::step_refused(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "a Gemma 4 run of {} rows past the {} its rings are bound for",
                            tokens.len(),
                            self.pool.lanes.word_rows()
                        ),
                    )));
                }
            }
        }
        // refused before a block is mapped, so a refused run leaves its seat holding what it held
        if runs
            .iter()
            .zip(&held)
            .any(|(&(_, _, first, _), &held)| first > held)
        {
            return Err(crate::kernels::schedule::step_refused(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a Gemma 4 run starting past what its seat holds",
            )));
        }
        let ready: Vec<(Seat, usize, usize)> = runs
            .iter()
            .map(|&(seat, tokens, first, _)| (seat, first, first + tokens.len()))
            .collect();
        self.ready_rows(&ready)?;
        let mut stepped = Vec::with_capacity(runs.len());
        for (&(seat, tokens, first, logits), held) in runs.iter().zip(held) {
            let tables = self.lane_tables(seat, first, first + tokens.len())?;
            stepped.push(Gemma4Run {
                tables,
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
        if let Some(staged) = self.pool.staged_seat()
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
        // **a seat with a ring breaks its chain once a block** (decision 4's `C`): its rings drop only once the chain
        // has drained, so the host drains it and steps on
        if self.pool.lanes.lanes() > 1
            && let ProgramPart::Gemma4(part) = &self.program
            && streams.iter().any(|stream| {
                part.chained_since_drop
                    .get(stream.region as usize)
                    .is_some_and(|count| *count >= GEMMA4_RING_CHAIN)
            })
        {
            return Err(busy("a seat with a ring drains its chain once a block"));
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
            .flat_map(|stream| self.lane_regions(stream.region as usize))
            .collect();
        self.pool.note_stepped(&seats);
        // **the pass's marks, taken at its submit** (decision 3), kept with it until the chain drains
        let marks = self.take_marks(
            streams
                .iter()
                .map(|stream| (stream.region as usize, stream.position as usize)),
        );
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.chained_runs.push_back(marks);
            for stream in streams {
                if let Some(count) = part.chained_since_drop.get_mut(stream.region as usize) {
                    *count += 1;
                }
            }
        }
        Ok(())
    }

    /// **Waits for the oldest chained pass of Gemma 4's program and reads its picks** ([`Gemma4Engine::complete_chained`]).
    ///
    /// # Errors
    /// No program, no pass on the card, a wait that fails, or a pick that does not name its word.
    pub(crate) fn gemma4_complete_chained(
        &mut self,
    ) -> io::Result<(Vec<crate::kernels::gemma4::Picked>, Duration)> {
        let completed = self.gemma4_engine()?.complete_chained();
        // (a pass that did not complete commits nothing: its marks go with it, and with the chain's where none is left)
        if completed.is_err()
            && let ProgramPart::Gemma4(part) = &mut self.program
        {
            let _ = part.chained_runs.pop_front();
        }
        // **the chain drained: the passes it ran commit their marks** (decision 3: no pass on the card reads a row a
        // drop moves now)
        if self.gemma4_chained_in_flight() == 0 {
            let marks: Vec<tenta_pool_runtime::LaneMark> = match &mut self.program {
                ProgramPart::Gemma4(part) => part.chained_runs.drain(..).flatten().collect(),
                _ => Vec::new(),
            };
            if completed.is_ok() {
                self.drop_after_effect(marks);
            }
        }
        completed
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
        // **a ring's prompt word is one piece** (decision 4): a word wider than a ring's `W` is the host's composition
        // error, refused by name before any effect (`INVALID`, never the room's `BUSY`): pieces committed one by one
        // would drop the rings below the word's base, where the host's retry of a later piece's wait cannot stand
        if self.pool.lanes.lanes() > 1 && tokens.len() > self.pool.lanes.word_rows() {
            return Err(io::Error::other(
                crate::plugin::AmdPluginRefusal::MalformedStepPayload(
                    "a Gemma 4 prompt word wider than its rings' piece",
                ),
            ));
        }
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
        if let Some(staged) = self.pool.staged_seat()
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

/// **Where a run's mark stands** (decision 3: the first row of the pass after it that may read the seat): a prompt
/// piece of several rows is followed at its end, since no road gives a written prompt piece back; a verify run (every
/// row read) may be rolled back to its own first row; a decode row (one row, chained or not) stays at its own row, since
/// a chained round settled into staging may be given up and its position stepped again (the one row `R` counts in `C`).
/// A mark at a prompt piece's own first row held its ring a whole piece past the window, past `R`.
pub(super) const fn next_pass_first(first: usize, rows: usize, read: RowsRead) -> usize {
    match read {
        RowsRead::None | RowsRead::Last if rows > 1 => first + rows,
        _ => first,
    }
}

/// **The lanes of a pool as an image's header names them** (ADR-0013 amendment of 2026-12-05): one a lane, its window
/// (zero for full attention), its first layer row and its rows; none for a pool of one lane, whose header is what it
/// was.
///
/// # Errors
///
/// A figure past a header's word.
pub(super) fn image_lanes_of(
    lanes: &tenta_pool_runtime::KvLanes,
) -> io::Result<Vec<(u32, u32, u32)>> {
    if lanes.lanes().len() == 1 {
        return Ok(Vec::new());
    }
    let word = |value: usize| {
        u32::try_from(value).map_err(|_| io::Error::other("a lane's figure past an image's word"))
    };
    lanes
        .lanes()
        .iter()
        .map(|lane| {
            Ok((
                word(lane.window.unwrap_or(0))?,
                word(lane.rows.first().copied().unwrap_or(0))?,
                word(lane.rows.len())?,
            ))
        })
        .collect()
}

/// **A pool asked in positions, as lane positions** (ADR-0069 amendment of 2026-12-05, decision 2): the host prices a
/// position at every row, and a block of a pool of `lanes` lanes holds one lane's rows (a lane is `g` rows, every lane
/// as wide, so a whole position is `lanes` lane positions); the same bytes are `lanes` times the positions. A fit reads
/// its blocks from the card at the lane's own size, and a whole pool is every region's blocks: both as asked. One lane
/// is the pool as asked. **At most `most` lane positions** (the blocks the table can address, the start review of the
/// ring switch): a lane's block holds a third of E2B's rows, so the bytes the host priced a pool of one lane by are
/// three times its blocks, and a default start's 26 GB was 270,333 blocks against the table's 131,072 and refused the
/// load; the bytes past them are memory no claim can reach, as a declared pool's are.
///
/// # Errors
///
/// A figure past the address space.
pub(super) fn lane_pool(pool: KvPoolSize, lanes: usize, most: usize) -> io::Result<KvPoolSize> {
    match pool {
        KvPoolSize::Positions(positions) => positions
            .checked_mul(lanes.max(1))
            .map(|positions| KvPoolSize::Positions(positions.min(most)))
            .ok_or_else(|| {
                io::Error::other("a Gemma 4 pool's lane positions past the address space")
            }),
        other => Ok(other),
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockOffset, GEMMA4_BLOCK_OFFSET};

    /// **A ring's marks are their passes', and their drop never takes a pass's answers** (the review's Medium of the
    /// engine commit): a chained pass's marks are taken at its submit and kept with it until the chain drains, a
    /// synchronous step's before it runs; the drop after the passes' effect answers no error (a stale mark drops
    /// nothing, `SeatLanes::commit_marks`, held by its host test; any other failure is the engine's ring fault, which the
    /// next step's preparation refuses by name); a pass that did not complete commits nothing.
    ///
    /// **Mutation caught:** a mark taken at collection (it carries the generation of whatever request the seat holds
    /// then), the drop's failure propagated after the effect (`?`), a fault no step refuses, or a failed pass's marks
    /// committed.
    /// **A ring pool's `W` is the host's prompt word, from a chain's rows to a wave's** (decision 4; road (3) of the ring's
    /// roads): the policy's chunk is taken as it is, one past either bound is refused by name, and one lane takes any.
    ///
    /// **Mutation caught:** a `W` of the engine's own (not the word's), or a bound dropped.
    #[test]
    fn a_ring_pools_w_is_the_hosts_prompt_word() {
        use super::{
            GEMMA4_RING_CHAIN, GEMMA4_RING_WORD_REFUSED, GEMMA4_WAVE_ROWS, ring_word_rows,
        };
        assert_eq!(ring_word_rows(21, 256).expect("a wave"), 256);
        assert_eq!(ring_word_rows(21, 64).expect("a word"), 64);
        assert_eq!(
            ring_word_rows(21, GEMMA4_RING_CHAIN).expect("a chain"),
            GEMMA4_RING_CHAIN
        );
        for refused in [GEMMA4_RING_CHAIN - 1, GEMMA4_WAVE_ROWS + 1, 2_048, 0] {
            let error = ring_word_rows(21, refused).expect_err("past a bound");
            assert!(
                error.to_string().contains(GEMMA4_RING_WORD_REFUSED),
                "{refused}"
            );
        }
        assert_eq!(ring_word_rows(1, 2_048).expect("one lane"), 2_048);
    }

    #[test]
    fn a_rings_marks_are_their_passes_and_their_drop_takes_no_answer() {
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
        let submit = body("fn gemma4_chained_submit(");
        let submitted = submit
            .find("engine.chained_submit(&view, &stepped, sources, draws)?")
            .expect("the submit");
        let marked = submit
            .find("self.take_marks(")
            .expect("the marks at submit");
        let kept = submit
            .find("part.chained_runs.push_back(marks)")
            .expect("kept with the pass");
        assert!(submitted < marked && marked < kept);
        let step = body("fn gemma4_step_drawn(");
        let marked = step
            .find("self.take_marks(")
            .expect("the marks before the step");
        let ran = step.find("engine.step_drawn(").expect("the step");
        let dropped = step
            .find("self.drop_after_effect(marks);")
            .expect("the drop");
        assert!(marked < ran && ran < dropped);
        // **a ring's prompt word is one piece**: a wider word is refused by name before its step
        let span = body("fn gemma4_prefill_span(");
        let refused = span
            .find("tokens.len() > self.pool.lanes.word_rows()")
            .expect("a wide word refused");
        let stepped = span.find("self.gemma4_step(").expect("the step");
        assert!(refused < stepped);
        assert!(!span.contains("tokens.chunks("));
        let complete = body("fn gemma4_complete_chained(");
        assert!(
            complete
                .contains("if completed.is_ok() {\n                self.drop_after_effect(marks);")
        );
        assert!(complete.contains("part.chained_runs.pop_front()"));
        let program = source
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .expect("the program's side");
        assert!(!program.contains("drop_after_effect(marks)?"));
        assert_eq!(program.matches(".mark(seat, first, first)").count(), 1);
        assert_eq!(
            program.matches("lanes.commit_marks(table, marks)").count(),
            1
        );
        assert!(!program.contains("lanes.commit(table"));
        let prepare = body("fn gemma4_prepare<'t>(");
        assert!(prepare.contains("&part.ring_fault"));
    }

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
        let mapped = prepare.find("self.lane_tables(seat,").expect("the rows");
        assert!(ready < mapped);
        // **every cut and release of a lane region is the seat's lanes'** (`SeatLanes::rewind` and `release`, ADR-0069
        // amendment of 2026-12-05): this program cuts, releases and promises no region of the table itself
        let program_side = source
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .expect("the program's side");
        for call in [
            "truncate_and_row(",
            ".truncate(",
            "table.release(",
            "table.reserve(",
            "map_and_row(",
        ] {
            assert!(
                !program_side.contains(call),
                "`{call}` cuts, releases, promises or maps a lane region past the seat's lanes"
            );
        }
        let step = body("fn gemma4_step_drawn(");
        let at = |needle: &str| step.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let prepared = at("self.gemma4_prepare(runs)?");
        let taken = at("KvStage::take_pass");
        let dispatched = at("engine.step_drawn(&view, &stepped, staged.as_mut(), draws)");
        assert!(prepared < taken && taken < dispatched);
        let program = include_str!("../gemma4.rs");
        // (the program's own tests are no dispatch of a step)
        // (whitespace collapsed and a method chain's breaks joined: `self.runner .push_loading(` is the push)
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
            "self.runner.push_loading(",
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
        // **every dispatch that is handed the pool's address names the arena it reads**: each use of a
        // name bound from `pool.place(...)` is followed by a loading push that names the load of that place's slot
        // (the slot where the layer's lane is a full one, none for a ring's: `KvLanes::load_of_row`'s rule)
        assert!(program.contains(
            "let load = self.lanes.lanes().get(lane).is_some_and(|kind| kind.window.is_none()).then_some(slot);"
        ));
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
                    push.starts_with("self.runner.push_loading"),
                    "the use at byte {}",
                    after + at
                );
                // (the place's arena is its lane's slot, `pool.place(slot, place)`: the push names the slot, and the name
                // is bound once a layer, from its row's lane, so no other figure shadows it before the push)
                let arena = place.split(", ").next().expect("the slot");
                assert_eq!(
                    program.matches(&format!("let {arena} ")).count()
                        + program.matches(&format!("let mut {arena} ")).count(),
                    0,
                    "`{arena}` bound by a plain `let`: a figure shadowing the layer's slot"
                );
                assert_eq!(arena, "slot", "the place's arena is the layer's slot");
                assert!(
                    call(push_at)
                        .trim_end()
                        .trim_end_matches(',')
                        .ends_with(", load"),
                    "the loading push at byte {push_at} names the slot's load"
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
        assert_eq!(flat.matches("push_loading( attention,").count(), 1);
        assert!(flat.contains("self.runner.push_loading( attention,"));
        // (the norms that write the pool, the key's and the value's, chained with the query's in one dispatch gated
        // on the load)
        assert!(flat.contains(
            "NormArguments::chained(&[keys, values, queries]).map_err(argument)?; \
             self.runner.push_loading(Gemma4Kernel::Norm, workgroups, &chain, load)?;"
        ));
        // and the runner's plain push is reached only through the program's one wrapper
        assert_eq!(program.matches("self.runner.push(").count(), 1);
    }

    /// **The programs that read and write a Gemma 4 pool address it as [`GEMMA4_BLOCK_OFFSET`] says**: every tiled
    /// attention program places its tile by 64-bit bases (no 32-bit block offset of the table's entry is left), and
    /// both norms write the pool row at a 64-bit offset; a program whose block offset is 32-bit says `Bits32`, and the
    /// pool is cut to `2^32` bytes of an arena.
    ///
    /// **Mutation caught:** the `far` tile turned off in kernel-forge (the attention before 2026-12-06), or
    /// `GEMMA4_BLOCK_OFFSET` left `Bits64` over a program that forms the offset in 32 bits.
    #[test]
    fn the_programs_address_a_pool_as_gemma4_block_offset_says() {
        let asm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("asm");
        let read = |name: &str| {
            std::fs::read_to_string(asm.join(format!("{name}_gfx1201_v1.s")))
                .expect("the program's source")
        };
        let mut wide = true;
        for shape in [
            "sliding",
            "full",
            "sliding_kv2",
            "full_kv2",
            "sliding_q16_kv8",
            "full_q16_kv1",
            "sliding_q32_kv16",
            "full_q32_kv4",
        ] {
            let source = read(&format!("gemma4_attention_tiled_{shape}"));
            let tile = source.contains("s_addc_u32 s37, s9, s39")
                && source.contains("s_addc_u32 s39, s11, s39");
            let narrow = source.contains("s_lshl_b32 s43, s43,")
                || source.lines().any(|line| {
                    let line = line.trim();
                    line.starts_with("global_load")
                        && (line.contains("s[8:9]") || line.contains("s[10:11]"))
                });
            assert!(tile != narrow, "{shape}: one way of placing a tile");
            wide &= tile;
        }
        for norm in ["gemma4_norm", "gemma4_norm_wide"] {
            let source = read(norm);
            wide &= source.contains("s_mul_hi_u32 s57, s51, s46")
                && source.contains("s_addc_u32 s57, s45, s57");
        }
        assert_eq!(
            GEMMA4_BLOCK_OFFSET,
            if wide {
                BlockOffset::Bits64
            } else {
                BlockOffset::Bits32
            }
        );
        // and what each answers: the table's ceiling, or 2^32 bytes of the 12B's 64 KiB blocks
        assert_eq!(
            BlockOffset::Bits64.addressable_blocks(&[65_536, 65_536]),
            tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS
        );
        assert_eq!(
            BlockOffset::Bits32.addressable_blocks(&[65_536, 65_536]),
            65_536
        );
        assert_eq!(BlockOffset::Bits32.addressable_blocks(&[131_072]), 32_768);
        assert_eq!(
            BlockOffset::Bits32.addressable_blocks(&[32_768, 16_384]),
            tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS
        );
    }

    /// **A pool asked in positions is the same bytes in lane positions** (the probe of 2026-12-05: the 12B with rings
    /// on cut 4,223 blocks of a lane, a twenty-first of the bytes the host priced, and refused 8 clients of 2K by 429):
    /// `lanes` times the positions, a fit and a whole pool as asked, one lane unchanged; and the lanes of every closed
    /// Gemma 4 shape are equally wide, so a whole position is that many lane positions.
    ///
    /// **Mutation caught:** the positions passed through (the probe's pool), scaled for one lane, or past the blocks the
    /// table addresses.
    #[test]
    fn a_pool_asked_in_positions_is_the_same_bytes_in_lane_positions() {
        use super::KvPoolSize;
        assert_eq!(
            super::lane_pool(KvPoolSize::Positions(67_568), 21, usize::MAX).expect("scaled"),
            KvPoolSize::Positions(67_568 * 21)
        );
        assert_eq!(
            super::lane_pool(KvPoolSize::Positions(67_568), 1, usize::MAX).expect("one lane"),
            KvPoolSize::Positions(67_568)
        );
        assert_eq!(
            super::lane_pool(KvPoolSize::FitDevice, 21, usize::MAX).expect("a fit"),
            KvPoolSize::FitDevice
        );
        assert_eq!(
            super::lane_pool(KvPoolSize::Whole, 21, usize::MAX).expect("whole"),
            KvPoolSize::Whole
        );
        // at most the blocks the table addresses: a default E2B start's 26 GB priced at one lane's position was 270,333
        // lane blocks against 131,072, and the load was refused
        let most = tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS * 16;
        assert_eq!(
            super::lane_pool(KvPoolSize::Positions(1_441_776), 3, most).expect("capped"),
            KvPoolSize::Positions(most)
        );
        for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let rows = tenta_pool_runtime::KvRows::of(&shape).expect("rows");
            let lanes = rows.lanes();
            assert!(
                lanes
                    .lanes()
                    .iter()
                    .all(|lane| lane.rows.len() == lanes.width())
            );
            assert_eq!(lanes.width() * lanes.lanes().len(), rows.rows());
        }
    }

    /// **A prompt piece's mark is its end; a decode row's and a verify's their own first row** (the 32-client probe of
    /// 2026-12-05: a prompt piece marked at its own first row held its ring a piece past `R`, and every later piece
    /// waited for room; a decode row marked at its end fenced the model at 8 clients, a settled round given up and its
    /// position stepped again reading a tile its ring had dropped).
    ///
    /// **Mutation caught:** a prompt piece marked at its own first row, a decode row or a verify marked past it.
    #[test]
    fn a_runs_mark_is_the_first_row_of_the_pass_after_it() {
        use tenta_schedule::shared_kv::RowsRead;
        assert_eq!(super::next_pass_first(512, 256, RowsRead::None), 768);
        assert_eq!(super::next_pass_first(768, 256, RowsRead::Last), 1_024);
        assert_eq!(super::next_pass_first(2_048, 1, RowsRead::Last), 2_048);
        assert_eq!(super::next_pass_first(2_048, 1, RowsRead::None), 2_048);
        assert_eq!(super::next_pass_first(2_048, 5, RowsRead::Every), 2_048);
    }
}
