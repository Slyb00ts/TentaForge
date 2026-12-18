// =============================================================================
// File: engine.rs
// Description: VoxCPM2 served on the card (group 51, ADR-0071): the model with its seats' records, the pool's table rows
//              the host maps, each seat's request (its flow schedule, CFG, patch bounds and next patch), a prompt in
//              chunks of rows, and a step call's patches in groups of one schedule, each group's patch and its walk
//              recorded once a schedule and a seat count.
// Example: let answers = engine.step(&[VoxRow { slot: 0, patch: 0, noise: &noise }])?;
// =============================================================================

//! **A step call is two recorded calls**: the patch of every named seat whose request walks one schedule (its flow, stop
//! head and samples; [`VoxModel::patch`]), read back, then the walk of the seats that go on ([`VoxModel::walk`]), left on
//! the stream behind the answer: the next word on the stream, or a host write, waits for it. A seat that stops takes no
//! walk, so it never writes a position past its request. A row's bits are the call naming it alone: every kernel's
//! answer for a row is its own row's, and the seats' records are gathered and scattered by slot.

use super::*;
use crate::driver::GrowableBuffer;
use crate::engine::pages::{PageMemory, PageTake, RecurrentPagePool};
use std::sync::Mutex;
use tenta_device::plugin::repr::{SPEECH_STEP_MAX_ROWS, SpeechPatchesInfoRepr};
use tenta_tts::voxcpm2::MOST_PROMPT;
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_voxcpm2::served::frame_major;

/// One seat's request.
#[derive(Clone, Copy, Debug)]
struct SeatRequest {
    schedule: usize,
    cfg: f32,
    min_patches: u32,
    max_patches: u32,
    /// The patch it steps next.
    next: u32,
    /// The positions its keys and values hold, its last patch counted once it was spoken (its walk may be pending).
    held: usize,
    stopped: bool,
    /// **Its last patch spoken and not yet taken in by the LMs** (group 51's answer complete on return): the record holds
    /// that patch, and the seat's next step call walks it first ([`VoxEngine::run_walk`]); a release drops it, nothing
    /// being in flight.
    walk_pending: bool,
}

/// **One row of a step call**: the seat `slot`'s patch `patch` from `noise` (`latent × frames`, channel-major).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VoxRow<'a> {
    pub slot: usize,
    pub patch: u32,
    pub noise: &'a [f32],
}

/// **One seat's prompt of a packed pass** ([`VoxEngine::prefill`]): its positions and latent patches, its flow schedule
/// and guidance, and its least and most patches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VoxPrompt<'a> {
    pub slot: usize,
    pub positions: &'a [Position],
    pub latents: &'a [f32],
    pub steps: &'a [EulerStep],
    pub cfg: f32,
    pub patches: (u32, u32),
}

/// **A row's answer**: its samples and whether its seat steps no more.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxPatch {
    pub samples: Vec<f32>,
    pub stop: bool,
    /// The patch held no number (`flow::holds_no_number`: its deciding stop logits or a sample not finite): no
    /// samples, its seat ended (ABI 89's `SPEECH_STOP_NO_NUMBER`).
    pub no_number: bool,
}

/// Each recorded graph's nodes ([`VoxEngine::recorded_nodes`]): the patch graphs by (schedule slot, seats), the walk
/// graphs by seats.
#[cfg(test)]
type RecordedNodes = (Vec<((usize, usize), usize)>, Vec<(usize, usize)>);

/// A group's recorded patch: the slots it reads, and its graph once recorded.
struct PatchCall {
    slots: Slots,
    graph: Option<RecordedGraph>,
    /// The engine's tick at its last replay (the least recent graph is dropped first past the graph budget).
    used: u64,
}

/// A walk's recorded call: its slots, its LM rows and its graph once recorded.
struct WalkCall {
    slots: Slots,
    rows: PassRows,
    graph: Option<RecordedGraph>,
    /// The engine's tick at its last replay.
    used: u64,
}

/// **The record arena**: reserved and mapped from page zero up to a frontier under the one budget, else whole.
struct RecordArena {
    arena: Option<GrowableBuffer>,
    view: DeviceBuffer,
    record: usize,
    mapped: usize,
}

impl PageMemory for RecordArena {
    fn map_up_to(&mut self, page: usize) -> R<bool> {
        if self.arena.is_none() || page < self.mapped {
            return Ok(true);
        }
        let from = self.mapped * self.record;
        let free = self.view.card().free_memory().map_err(fail)?;
        let Some(arena) = self.arena.as_mut() else {
            return Ok(true);
        };
        match arena.map_beside(from, (page + 1) * self.record - from, free) {
            Ok(_) => {
                self.mapped = page + 1;
                Ok(true)
            }
            Err(error) if error.is_budget_short() || error.is_out_of_memory() => Ok(false),
            Err(error) => Err(fail(error)),
        }
    }

    fn zero(&mut self, page: usize) -> R<()> {
        self.view
            .view(page * self.record, self.record)
            .map_err(fail)?
            .fill(0)
            .map_err(fail)
    }

    fn frontier(&self) -> Option<usize> {
        self.arena.as_ref().map(|_| self.mapped)
    }
}

/// **The seats' stream state records** (ADR-0071 §4: a record of `P` beside a seat's blocks): a page of the shared page
/// table a seat, taken at its acquire and given back at its release.
struct RecordPages {
    table: RecurrentPagePool,
    memory: RecordArena,
}

impl RecordPages {
    /// The bytes the next page a seat takes maps (zero where it lies below the mapped frontier, or with no budget).
    fn next_map_bytes(&self) -> u64 {
        let Some(arena) = self.memory.arena.as_ref() else {
            return 0;
        };
        let lowest = self
            .table
            .lowest_free()
            .map_or(self.memory.mapped, |page| page as usize);
        if lowest < self.memory.mapped {
            return 0;
        }
        let granule = arena.granule();
        let (from, to) = (
            self.memory.mapped * self.memory.record,
            (lowest + 1) * self.memory.record,
        );
        ((to.div_ceil(granule) - from.div_ceil(granule)) * granule) as u64
    }

    /// Unmaps the arena past the highest page a seat holds; the bytes given back.
    fn trim(&mut self) -> R<usize> {
        let live = self.table.top();
        let record = self.memory.record;
        let Some(arena) = self.memory.arena.as_mut() else {
            return Ok(0);
        };
        if live >= self.memory.mapped {
            return Ok(0);
        }
        let (granule, reserved) = (arena.granule(), arena.reserved());
        let from = live * record;
        let end = (self.memory.mapped * record)
            .next_multiple_of(granule)
            .min(reserved);
        self.memory.mapped = live;
        let freed = arena.unmap(from, end - from).map_err(fail)?;
        self.table.note_frontier(self.memory.frontier());
        Ok(freed)
    }
}

/// **VoxCPM2 on one card, served**: the model, its seats' records, its key/value pool and the calls it has recorded.
pub(crate) struct VoxEngine {
    model: VoxModel,
    stream: Stream,
    scratch: VoxScratch,
    vae: VaeScratch,
    states: SeatStates,
    records: Mutex<RecordPages>,
    pool: CachePool,
    /// Table entries a seat (its row's room), and each seat's row as the host wrote it.
    max_blocks: usize,
    rows: Vec<Vec<u32>>,
    requests: Vec<Option<SeatRequest>>,
    /// The schedules held, by their steps' bits, each with its time rows in its slot of `time_rows`.
    schedules: Vec<Option<(ScheduleKey, ScheduleRows)>>,
    time_rows: DeviceBuffer,
    patches: HashMap<(usize, usize), PatchCall>,
    walks: HashMap<usize, WalkCall>,
    /// The nodes the recorded graphs hold, at most the graph budget's ([`VoxModel::graph_budget`]), and the replays' clock.
    graph_nodes: usize,
    tick: u64,
    /// The most nodes the graphs held at once, each just past an instantiation.
    #[cfg(test)]
    most_graph_nodes: usize,
    /// The bytes the round's step buffers (scratch, the VAE's scratch, the time rows) take on the card, an account of
    /// its ledger; declared last, so every buffer that lies in the reservation drops first.
    #[cfg(test)]
    steps_held: u64,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// A schedule's steps by their bits: `(t, dt, guided)` each.
type ScheduleKey = Vec<(u32, u32, bool)>;

fn schedule_key(steps: &[EulerStep]) -> ScheduleKey {
    steps
        .iter()
        .map(|step| (step.t.to_bits(), step.dt.to_bits(), step.guided))
        .collect()
}

impl VoxEngine {
    /// **The engine of `model` for `seats` seats** over a pool of `pool_blocks` blocks, a seat's row at most
    /// `max_blocks` entries; the pool reserved and mapped as rows name blocks under the one budget (`one_budget`).
    ///
    /// # Errors
    /// The card's refusal.
    pub fn new(
        model: VoxModel,
        seats: usize,
        (pool_blocks, max_blocks): (usize, usize),
        one_budget: bool,
    ) -> R<Self> {
        let round = SPEECH_STEP_MAX_ROWS;
        let count =
            crate::engine::held::Held::open(model.card(), crate::engine::held::HeldKind::Steps);
        let scratch = model.scratch(PROMPT_CHUNK, round)?;
        let vae = model.vae_scratch(round)?;
        let time_rows = model.time_rows()?;
        let (steps_held, small_steps) = count.close();
        // the graphs' budget is charged at the build beside the round's step buffers, whatever is recorded
        let class_accounts = crate::engine::held::class_accounts(
            model.card(),
            0,
            steps_held + model.graph_budget().bytes(),
        );
        let record = model.state_parts().floats * 4;
        let (states, arena) = if one_budget {
            let arena = model
                .card()
                .reserve_growable(seats.max(1) * record, record)
                .map_err(fail)?;
            (
                SeatStates {
                    buffer: arena.buffer(),
                    slots: seats,
                },
                Some(arena),
            )
        } else {
            (model.seat_states(seats)?, None)
        };
        let records = Mutex::new(RecordPages {
            table: RecurrentPagePool::new(seats, seats, record as u64),
            memory: RecordArena {
                arena,
                view: states.buffer.alias(0, states.buffer.len()).map_err(fail)?,
                record,
                mapped: 0,
            },
        });
        let pool = model.cache_pool(pool_blocks, seats * max_blocks, one_budget)?;
        let stream = model
            .card()
            .create_stream(crate::driver::StreamKind::blocking())
            .map_err(fail)?;
        let mut engine = Self {
            model,
            stream,
            scratch,
            vae,
            states,
            records,
            pool,
            max_blocks,
            rows: vec![Vec::new(); seats],
            requests: vec![None; seats],
            schedules: (0..SCHEDULE_SLOTS).map(|_| None).collect(),
            time_rows,
            patches: HashMap::new(),
            walks: HashMap::new(),
            graph_nodes: 0,
            tick: 0,
            #[cfg(test)]
            most_graph_nodes: 0,
            #[cfg(test)]
            steps_held,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        };
        engine.record_default_graphs()?;
        Ok(engine)
    }

    /// The nodes the recorded graphs hold.
    #[cfg(test)]
    pub(crate) fn graph_nodes(&self) -> usize {
        self.graph_nodes
    }

    /// The graphs recorded and kept, patch and walk graphs together.
    pub(crate) fn graphs(&self) -> usize {
        self.patches
            .values()
            .filter(|call| call.graph.is_some())
            .count()
            + self
                .walks
                .values()
                .filter(|call| call.graph.is_some())
                .count()
    }

    /// The most nodes the recorded graphs held at once since the build began.
    #[cfg(test)]
    pub(crate) const fn most_graph_nodes(&self) -> usize {
        self.most_graph_nodes
    }

    /// Each recorded graph's nodes: the patch graphs by (schedule slot, seats), then the walk graphs by seats.
    #[cfg(test)]
    pub(crate) fn recorded_nodes(&self) -> RecordedNodes {
        let mut patches: Vec<_> = self
            .patches
            .iter()
            .filter_map(|(key, call)| call.graph.as_ref().map(|graph| (*key, graph.nodes())))
            .collect();
        let mut walks: Vec<_> = self
            .walks
            .iter()
            .filter_map(|(key, call)| call.graph.as_ref().map(|graph| (*key, graph.nodes())))
            .collect();
        patches.sort_unstable();
        walks.sort_unstable();
        (patches, walks)
    }

    /// **The default schedule's graphs recorded at the build**: a patch graph at the default flow steps and a walk graph
    /// for every round of 1 to [`SPEECH_STEP_MAX_ROWS`] seats (at most the engine's seats), the whole of the graphs'
    /// budget the price charges ([`VoxModel::graph_budget`]), so the card holds what the price names from the start and no round of
    /// a new size records inside a request. Another schedule records at its first use, the least recently replayed
    /// graphs dropped to make room.
    ///
    /// # Errors
    /// The card's refusal.
    fn record_default_graphs(&mut self) -> R<()> {
        let steps = flow::schedule(flow::DEFAULT_STEPS);
        let schedule = self.schedule(&steps, &[])?;
        for count in 1..=SPEECH_STEP_MAX_ROWS.min(self.seats()) {
            let pages: Vec<u32> = (0..word(count)?).collect();
            let mut patch = PatchCall {
                slots: self.model.slots(&self.states, &pages)?,
                graph: None,
                used: 0,
            };
            let rows = &self.schedules[schedule]
                .as_ref()
                .ok_or_else(|| invalid("a schedule slot holds no schedule"))?
                .1;
            let (model, stream, scratch, vae, states) = (
                &self.model,
                &self.stream,
                &self.scratch,
                &self.vae,
                &self.states,
            );
            let recorded = VoxModel::capture(stream, || {
                model.patch(stream, (scratch, vae), states, &patch.slots, rows)
            })?;
            patch.graph = self.keep_graph(recorded)?;
            // each stamped by the replay clock, so the least recently used is one graph, never an order of the hash map
            self.tick += 1;
            patch.used = self.tick;
            self.patches.insert((schedule, count), patch);
            let mut walk = WalkCall {
                slots: self.model.slots(&self.states, &pages)?,
                rows: self.model.pass_rows(&vec![(0, 0, 0, 1); count])?,
                graph: None,
                used: 0,
            };
            let (model, stream, scratch, states, pool) = (
                &self.model,
                &self.stream,
                &self.scratch,
                &self.states,
                &self.pool,
            );
            let recorded = VoxModel::capture(stream, || {
                model.walk(stream, scratch, states, &walk.slots, &walk.rows, pool)
            })?;
            walk.graph = self.keep_graph(recorded)?;
            self.tick += 1;
            walk.used = self.tick;
            self.walks.insert(count, walk);
        }
        Ok(())
    }

    #[cfg(test)]
    /// **The bytes the engine holds on the card outside `P`**, as the card's ledger accounts them: the model's weights
    /// and step buffers and the round's step buffers.
    #[must_use]
    pub const fn held_bytes(&self) -> u64 {
        self.model.weights_held + self.model.steps_held + self.steps_held
    }

    /// The seats.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.requests.len()
    }

    /// The pool's blocks mapped now.
    #[must_use]
    pub fn pool_mapped(&self) -> usize {
        self.pool.mapped()
    }

    /// **The bytes the pool holds mapped now** (the cache pool's `mapped_bytes`): its reservations' granules under the one
    /// budget, every block at `block_bytes` outside it.
    #[must_use]
    pub fn pool_mapped_bytes(&self, block_bytes: u64) -> u64 {
        self.pool.mapped_bytes(block_bytes)
    }

    /// **What the model is** (`get_speech_patches`): its rates, its patch, its bounds, its flow's defaults, its markers
    /// and the bytes of a seat's stream state record, as the shared shape answers them; one prompt call takes at most
    /// [`MOST_PROMPT`] positions.
    ///
    /// # Errors
    /// A figure past its word, or an answer out of the group's bounds.
    pub fn info(&self) -> R<SpeechPatchesInfoRepr> {
        self.model
            .shape
            .speech_info(MOST_PROMPT, self.record_bytes())
            .map_err(refused)
    }

    /// **Where seat `slot`'s request stands** (`None` with none, or stopped): its prompt's positions, the patches it
    /// spoke, its most patches and its next patch.
    #[must_use]
    pub fn standing(&self, slot: usize) -> Option<(usize, usize, usize, u32)> {
        let request = self
            .requests
            .get(slot)
            .copied()
            .flatten()
            .filter(|request| !request.stopped)?;
        let spoken = request.next as usize;
        Some((
            request.held - spoken,
            spoken,
            request.max_patches as usize,
            request.next,
        ))
    }

    fn check_seat(&self, slot: usize) -> R<()> {
        if slot >= self.seats() {
            return Err(invalid(format!(
                "seat {slot} is outside the engine's {}",
                self.seats()
            )));
        }
        Ok(())
    }

    /// **Seat `slot`'s block-table row**: its blocks mapped (the one budget) and its row written.
    ///
    /// # Errors
    /// A seat or row past the limits, a block past the pool, or [`crate::engine::POOL_FULL`].
    pub fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        self.check_seat(slot)?;
        if row.len() > self.max_blocks {
            return Err(invalid(format!(
                "a row of {} entries past the {} a seat holds",
                row.len(),
                self.max_blocks
            )));
        }
        if let Some(top) = row.iter().max() {
            self.pool
                .map_through(self.model.card(), *top as usize + 1)?;
        }
        self.pool
            .table
            .view(slot * self.max_blocks * 4, row.len() * 4)
            .map_err(fail)?
            .write(&words_bytes(row))
            .map_err(fail)?;
        self.rows[slot] = row.to_vec();
        Ok(())
    }

    /// **Seat `slot` ends its request**: nothing of a call is in flight past its return, so a walk still pending is
    /// dropped with the request, never launched.
    ///
    /// # Errors
    /// A seat past the engine's, or the card's refusal.
    pub fn release(&mut self, slot: usize) -> R<()> {
        self.check_seat(slot)?;
        self.stream.synchronize().map_err(fail)?;
        self.requests[slot] = None;
        self.records().table.give_back(slot);
        Ok(())
    }

    fn records(&self) -> std::sync::MutexGuard<'_, RecordPages> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The page of seat `slot`'s record.
    fn page(&self, slot: usize) -> R<u32> {
        self.records()
            .table
            .page(slot)
            .ok_or_else(|| invalid(format!("seat {slot} holds no state record")))
    }

    /// How many of `seats` hold no record yet.
    #[must_use]
    pub fn records_missing(&self, seats: &[usize]) -> usize {
        let records = self.records();
        seats
            .iter()
            .filter(|seat| records.table.page(**seat).is_none())
            .count()
    }

    /// The records free by count, and of those the ones with memory behind them.
    #[must_use]
    pub fn records_free(&self) -> (usize, usize) {
        let records = self.records();
        (records.table.free_pages(), records.table.spare_pages())
    }

    /// The bytes of one seat's record.
    #[must_use]
    pub fn record_bytes(&self) -> u64 {
        self.records().memory.record as u64
    }

    /// The bytes seat `slot`'s record holds (zero with none).
    #[must_use]
    pub fn seat_record_bytes(&self, slot: usize) -> u64 {
        let records = self.records();
        records
            .table
            .page(slot)
            .map_or(0, |_| records.memory.record as u64)
    }

    /// **The bytes the records hold mapped under the one budget** (zero without it).
    #[must_use]
    pub fn records_mapped(&self) -> u64 {
        self.records()
            .memory
            .arena
            .as_ref()
            .map_or(0, |arena| arena.mapped_bytes() as u64)
    }

    /// **The most bytes every seat's record maps under the one budget**: the arena's reservation, in whole granules.
    #[must_use]
    pub fn records_most(&self) -> u64 {
        self.records()
            .memory
            .arena
            .as_ref()
            .map_or(0, |arena| arena.reserved() as u64)
    }

    /// The bytes the next record a seat takes maps.
    #[must_use]
    pub fn next_record_map_bytes(&self) -> u64 {
        self.records().next_map_bytes()
    }

    /// **The records' arena past the highest page held given back** (the one budget); the bytes.
    ///
    /// # Errors
    /// The card's refusal.
    pub fn trim_records(&self) -> R<usize> {
        self.records().trim()
    }

    /// **Seat `slot` takes its stream state record** (at its acquire): a page of the table, mapped under the one budget.
    ///
    /// # Errors
    /// [`crate::engine::NO_STATE_PAGE`] (every page held), [`crate::engine::NO_STATE_PAGE_ROOM`] (a page the card cannot
    /// map now), or the card's refusal.
    pub fn acquire_state(&self, slot: usize) -> R<()> {
        self.check_seat(slot)?;
        let mut records = self.records();
        let RecordPages { table, memory } = &mut *records;
        match table.take(slot, memory)? {
            PageTake::Taken(_) => Ok(()),
            PageTake::NoPage => Err(EngineError(crate::engine::NO_STATE_PAGE.into())),
            PageTake::NoRoom => Err(EngineError(crate::engine::NO_STATE_PAGE_ROOM.into())),
        }
    }

    /// Whether seat `slot` holds a request.
    #[must_use]
    pub fn holds(&self, slot: usize) -> bool {
        self.requests.get(slot).is_some_and(Option::is_some)
    }

    /// The positions seat `slot`'s request holds (zero with none).
    #[must_use]
    pub fn held(&self, slot: usize) -> usize {
        self.requests
            .get(slot)
            .copied()
            .flatten()
            .map_or(0, |request| request.held)
    }

    /// The cache place of seat `slot`'s position `position`.
    fn place(&self, slot: usize, position: usize) -> R<u32> {
        let block = self.rows[slot]
            .get(position / vk::CACHE_BLOCK as usize)
            .ok_or_else(|| {
                invalid(format!(
                    "seat {slot}'s row holds no block of position {position}"
                ))
            })?;
        word(*block as usize * vk::CACHE_BLOCK as usize + position % vk::CACHE_BLOCK as usize)
    }

    /// The LM row of seat `slot`'s position `position`: `(position, place, the seat's first table entry, its length)`.
    fn lm_row(&self, slot: usize, position: usize) -> R<(u32, u32, u32, u32)> {
        Ok((
            word(position)?,
            self.place(slot, position)?,
            word(slot * self.max_blocks)?,
            word(position + 1)?,
        ))
    }

    /// **The slot of `steps`' time rows**, computed once a schedule: a schedule held is reused, a new one takes a free
    /// slot or one no live seat walks and `kept` does not name (its recorded patches dropped with it); past
    /// [`SCHEDULE_SLOTS`] schedules walked at once it is refused by name.
    fn schedule(&mut self, steps: &[EulerStep], kept: &[usize]) -> R<usize> {
        let key = schedule_key(steps);
        if let Some(at) = self
            .schedules
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(seen, _)| *seen == key))
        {
            return Ok(at);
        }
        if steps.is_empty() || steps.len() > flow::MAX_STEPS as usize {
            return Err(invalid("a schedule of no step or past the most"));
        }
        let walked = |at: usize| {
            self.requests
                .iter()
                .flatten()
                .any(|request| request.schedule == at)
        };
        let at = (0..self.schedules.len())
            .find(|&at| self.schedules[at].is_none())
            .or_else(|| (0..self.schedules.len()).find(|&at| !walked(at) && !kept.contains(&at)))
            .ok_or_else(|| invalid("every schedule slot is walked by a live seat: the engine holds 32 schedules at once"))?;
        self.schedules[at] = None;
        let mut freed = 0;
        self.patches.retain(|(schedule, _), call| {
            let keep = *schedule != at;
            if !keep {
                freed += call.graph.as_ref().map_or(0, RecordedGraph::nodes);
            }
            keep
        });
        self.graph_nodes -= freed;
        let slot = self.model.shape.time_slot_bytes();
        let rows = self.time_rows.alias(at * slot, slot).map_err(fail)?;
        let rows = self
            .model
            .schedule_rows(&self.stream, &self.scratch, steps, rows)?;
        self.schedules[at] = Some((key, rows));
        Ok(at)
    }

    /// **The prompts of one or more seats in one pass** (each over the rows the host mapped): every prompt's positions
    /// laid end to end in the call's order and run through both LMs in passes of at most [`PROMPT_CHUNK`] rows (a pass
    /// cut short where its audio patches would pass the local encoder's rows), each row its own
    /// seat's (its position, cache place, table and causal bound), so a seat's state is bit for bit its prompt's alone.
    /// A pass's audio positions name its own patches in order of first use; a seat's record is written in the pass its
    /// prompt ends in, and its request is kept at patch 0.
    ///
    /// Every prompt is admitted before any effect: a seat named twice, a seat that holds a request or no record, a
    /// prompt and its patches past the positions, a request of no patch or step, or more schedules than the engine holds
    /// refuse the call whole.
    ///
    /// # Errors
    /// What is refused above, a position past the row the host mapped, a malformed prompt, or the card's refusal.
    pub fn prefill(&mut self, prompts: &[VoxPrompt<'_>]) -> R<()> {
        if prompts.is_empty() {
            return Err(invalid("a prompt pass of no seat"));
        }
        let d = &self.model.shape;
        let (patch, window) = (d.patch_values(), d.max_length);
        let mut pages = Vec::with_capacity(prompts.len());
        for (at, prompt) in prompts.iter().enumerate() {
            self.check_seat(prompt.slot)?;
            if prompts[..at].iter().any(|seen| seen.slot == prompt.slot) {
                return Err(invalid(format!("seat {} named twice", prompt.slot)));
            }
            if self.holds(prompt.slot) {
                return Err(invalid(format!("seat {} holds a request", prompt.slot)));
            }
            let (min_patches, max_patches) = prompt.patches;
            if prompt.positions.is_empty()
                || prompt.positions.len() + max_patches as usize > window
                || max_patches == 0
                || min_patches > max_patches
                || prompt.steps.is_empty()
                || !prompt.cfg.is_finite()
                || !prompt.latents.len().is_multiple_of(patch)
            {
                return Err(invalid(
                    "a prompt and its patches past the positions, or a request of no patch or step",
                ));
            }
            pages.push(self.page(prompt.slot)? as usize);
        }
        let mut keys: Vec<ScheduleKey> = prompts
            .iter()
            .map(|prompt| schedule_key(prompt.steps))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        if keys.len() > self.schedules.len() {
            return Err(invalid(
                "a prompt pass of more schedules than the engine holds",
            ));
        }
        // **every record starts from zeros at its prompt** (the decoder's left contexts, the LMs' last rows, the last
        // patch): a seat lent again with its page kept begins as a fresh one, never from the last request's tail
        self.stream.synchronize().map_err(fail)?;
        for page in &pages {
            self.records().memory.zero(*page)?;
        }
        // the call's schedules are taken together: one taken for an earlier prompt is never the one a later prompt evicts
        let mut schedules: Vec<usize> = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let at = self.schedule(prompt.steps, &schedules)?;
            schedules.push(at);
        }
        let flat: Vec<(usize, usize)> = prompts
            .iter()
            .enumerate()
            .flat_map(|(at, prompt)| {
                (0..prompt.positions.len()).map(move |position| (at, position))
            })
            .collect();
        // **the passes**: at most the scratch's rows each, and at most the patches the local encoder's rows hold
        let width = PROMPT_CHUNK.min(self.scratch.rows);
        let most_patches = self.scratch.rows / self.model.shape.encoder_segment().max(1);
        let mut passes: Vec<&[(usize, usize)]> = Vec::new();
        let (mut from, mut patches) = (0, Vec::<(usize, u32)>::new());
        for (at, &(prompt, position)) in flat.iter().enumerate() {
            let audio = match prompts[prompt].positions[position] {
                Position::Audio(own) => Some((prompt, own)),
                Position::Text(_) => None,
            };
            // a patch is new to the pass it lands in: membership is asked after a cut clears the pass (a patch named
            // again across a cut is the new pass's own, as its execution counts it)
            let new = |patches: &[(usize, u32)]| audio.filter(|patch| !patches.contains(patch));
            if at - from == width || (new(&patches).is_some() && patches.len() == most_patches) {
                passes.push(&flat[from..at]);
                from = at;
                patches.clear();
            }
            if let Some(patch) = new(&patches) {
                patches.push(patch);
            }
        }
        passes.push(&flat[from..]);
        for chunk in passes {
            // the pass's audio positions name its own patches, in order of first use
            let mut taken: Vec<(usize, u32)> = Vec::new();
            let mut local = Vec::with_capacity(chunk.len());
            let mut ends = Vec::new();
            for (row, &(at, position)) in chunk.iter().enumerate() {
                let prompt = &prompts[at];
                let named = match prompt.positions[position] {
                    Position::Text(id) => Position::Text(id),
                    Position::Audio(own) => {
                        let index = taken
                            .iter()
                            .position(|seen| *seen == (at, own))
                            .unwrap_or_else(|| {
                                taken.push((at, own));
                                taken.len() - 1
                            });
                        Position::Audio(word(index)?)
                    }
                };
                if position + 1 == prompt.positions.len() {
                    ends.push(PromptEnd {
                        row,
                        record: pages[at],
                        patch: match named {
                            Position::Audio(index) => Some(index),
                            Position::Text(_) => None,
                        },
                    });
                }
                local.push(named);
            }
            let mut own = Vec::with_capacity(taken.len() * patch);
            for &(at, index) in &taken {
                let from = index as usize * patch;
                own.extend_from_slice(
                    prompts[at].latents.get(from..from + patch).ok_or_else(|| {
                        invalid(format!("audio patch {index} is past the latents"))
                    })?,
                );
            }
            let prompt = self.model.prompt_rows(&local, &own)?;
            let rows = chunk
                .iter()
                .map(|&(at, position)| self.lm_row(prompts[at].slot, position))
                .collect::<R<Vec<_>>>()?;
            let pass = self.model.prompt_pass_rows(&rows)?;
            self.model.prefill(
                &self.stream,
                &self.scratch,
                (&self.states, &ends),
                &prompt,
                &pass,
                &self.pool,
            )?;
            // the pass's buffers are dropped here: what reads them lands first
            self.stream.synchronize().map_err(fail)?;
        }
        for (prompt, schedule) in prompts.iter().zip(schedules) {
            self.requests[prompt.slot] = Some(SeatRequest {
                schedule,
                cfg: prompt.cfg,
                min_patches: prompt.patches.0,
                max_patches: prompt.patches.1,
                next: 0,
                held: prompt.positions.len(),
                stopped: false,
                walk_pending: false,
            });
        }
        Ok(())
    }

    /// **A row admitted to its seat**: a request at this patch, not stopped, its noise a patch's, its walk's position
    /// inside the row the host mapped.
    fn admit_row(&self, row: &VoxRow<'_>) -> R<SeatRequest> {
        self.check_seat(row.slot)?;
        let request = self.requests[row.slot]
            .ok_or_else(|| invalid(format!("seat {} holds no request", row.slot)))?;
        if request.stopped || request.next != row.patch {
            return Err(invalid(format!(
                "seat {} steps patch {}, not {}",
                row.slot, request.next, row.patch
            )));
        }
        if row.noise.len() != self.model.shape.patch_values() {
            return Err(invalid("noise of another length than a patch"));
        }
        self.place(row.slot, request.held)?;
        Ok(request)
    }

    /// **One call's rows**, each answered alone: its seat's next patch's samples and stop, or that row's refusal. A
    /// call of more than [`SPEECH_STEP_MAX_ROWS`] rows or naming a seat twice is refused whole. The call's first work is
    /// the walk of each admitted seat's last patch into the LMs; every launch it makes has landed before it returns, so
    /// a walk that fails is this call's own failure.
    ///
    /// # Errors
    /// The call's shape, or the card's refusal (the call's whole).
    pub fn step(&mut self, rows: &[VoxRow<'_>]) -> R<Vec<R<VoxPatch>>> {
        let mut seen = std::collections::HashSet::new();
        if rows.is_empty()
            || rows.len() > SPEECH_STEP_MAX_ROWS
            || rows.iter().any(|row| !seen.insert(row.slot))
        {
            return Err(invalid(
                "a call of no row, of more than 32, or naming a seat twice",
            ));
        }
        let (latent, frames) = (self.model.shape.latent_width, self.model.shape.patch_frames);
        let samples = self.model.shape.patch_samples();
        let mut answers: Vec<Option<R<VoxPatch>>> = (0..rows.len()).map(|_| None).collect();
        let mut groups: Vec<(usize, Vec<(usize, SeatRequest)>)> = Vec::new();
        for (at, row) in rows.iter().enumerate() {
            match self.admit_row(row) {
                Ok(request) => match groups
                    .iter_mut()
                    .find(|(schedule, _)| *schedule == request.schedule)
                {
                    Some((_, members)) => members.push((at, request)),
                    None => groups.push((request.schedule, vec![(at, request)])),
                },
                Err(refusal) => answers[at] = Some(Err(refusal)),
            }
        }
        // **each admitted seat's last patch taken in by the LMs first**: the walk a seat's last round left pending, in row
        // order, before any round of this call reads what it writes
        let mut pending: Vec<(usize, usize)> = groups
            .iter()
            .flat_map(|(_, members)| members.iter())
            .filter(|(_, request)| request.walk_pending)
            .map(|(at, _)| (*at, rows[*at].slot))
            .collect();
        pending.sort_unstable();
        if !pending.is_empty() {
            let seats: Vec<usize> = pending.iter().map(|(_, seat)| *seat).collect();
            self.run_walk(&seats)?;
        }
        for (schedule, members) in &groups {
            let count = members.len();
            let slots: Vec<u32> = members
                .iter()
                .map(|(at, _)| self.page(rows[*at].slot))
                .collect::<R<_>>()?;
            let mut noise = Vec::with_capacity(count * latent * frames);
            for (at, _) in members {
                noise.extend(
                    frame_major(rows[*at].noise, latent, frames)
                        .ok_or_else(|| invalid("noise of another length than a patch"))?,
                );
            }
            self.scratch
                .noise
                .view(0, noise.len() * 4)
                .map_err(fail)?
                .write(&floats_bytes(&noise))
                .map_err(fail)?;
            let cfgs: Vec<f32> = members.iter().map(|(_, request)| request.cfg).collect();
            self.scratch
                .cfg
                .view(0, count * 4)
                .map_err(fail)?
                .write(&floats_bytes(&cfgs))
                .map_err(fail)?;
            self.run_patch(*schedule, &slots)?;
            self.stream.synchronize().map_err(fail)?;
            let stride = self.model.stop_stride();
            let logits = read_floats(&self.scratch.logits, 0, count * stride)?;
            let audio = read_floats(&self.vae.samples, 0, count * samples)?;
            for (index, (at, request)) in members.iter().enumerate() {
                let seat = rows[*at].slot;
                let decided = [logits[index * stride], logits[index * stride + 1]];
                let patch = &audio[index * samples..(index + 1) * samples];
                // a patch with no number answers none of its samples and its seat speaks no more
                if flow::holds_no_number(decided, patch) {
                    if let Some(kept) = self.requests[seat].as_mut() {
                        kept.next += 1;
                        kept.stopped = true;
                        kept.walk_pending = false;
                    }
                    answers[*at] = Some(Ok(VoxPatch {
                        samples: Vec::new(),
                        stop: true,
                        no_number: true,
                    }));
                    continue;
                }
                let chosen = decided[1] > decided[0];
                let stop = flow::stops(
                    request.next,
                    chosen,
                    request.min_patches,
                    request.max_patches,
                );
                // a seat that goes on holds its patch's position from here, its walk the first work of its next call
                if let Some(kept) = self.requests[seat].as_mut() {
                    kept.next += 1;
                    kept.stopped = stop;
                    if !stop {
                        kept.held += 1;
                        kept.walk_pending = true;
                    }
                }
                answers[*at] = Some(Ok(VoxPatch {
                    samples: patch.to_vec(),
                    stop,
                    no_number: false,
                }));
            }
        }
        Ok(answers
            .into_iter()
            .map(|answer| answer.unwrap_or_else(|| Err(invalid("a row no group answered"))))
            .collect())
    }

    /// The patch of `slots` under schedule `schedule`, its recorded graph replayed (recorded at its first use).
    fn run_patch(&mut self, schedule: usize, slots: &[u32]) -> R<()> {
        let key = (schedule, slots.len());
        let mut call = match self.patches.remove(&key) {
            Some(call) => {
                call.slots.rewrite(slots)?;
                call
            }
            None => PatchCall {
                slots: self.model.slots(&self.states, slots)?,
                graph: None,
                used: 0,
            },
        };
        self.tick += 1;
        call.used = self.tick;
        let rows = &self.schedules[schedule]
            .as_ref()
            .ok_or_else(|| invalid("a schedule slot holds no schedule"))?
            .1;
        let (model, stream, scratch, vae, states) = (
            &self.model,
            &self.stream,
            &self.scratch,
            &self.vae,
            &self.states,
        );
        let recorded = if call.graph.is_none() {
            VoxModel::capture(stream, || {
                model.patch(stream, (scratch, vae), states, &call.slots, rows)
            })?
        } else {
            None
        };
        if recorded.is_some() {
            call.graph = self.keep_graph(recorded)?;
        }
        let (model, stream, scratch, vae, states) = (
            &self.model,
            &self.stream,
            &self.scratch,
            &self.vae,
            &self.states,
        );
        let rows = &self.schedules[schedule]
            .as_ref()
            .ok_or_else(|| invalid("a schedule slot holds no schedule"))?
            .1;
        let ran = match &call.graph {
            Some(graph) => graph.launch(stream),
            None => model.patch(stream, (scratch, vae), states, &call.slots, rows),
        };
        self.patches.insert(key, call);
        ran
    }

    /// **The walk of `seats`' pending patches back into the LMs**, enqueued as the first work of their next step call (a
    /// client's first audio does not wait for it, and the call's round lands it with its own): each seat's last held
    /// position written from its record's patch.
    fn run_walk(&mut self, seats: &[usize]) -> R<()> {
        let slots: Vec<u32> = seats
            .iter()
            .map(|seat| self.page(*seat))
            .collect::<R<_>>()?;
        let lm_rows = seats
            .iter()
            .map(|&seat| self.lm_row(seat, self.held(seat).saturating_sub(1)))
            .collect::<R<Vec<_>>>()?;
        let mut call = match self.walks.remove(&seats.len()) {
            Some(call) => {
                call.slots.rewrite(&slots)?;
                call.rows.rewrite(&lm_rows)?;
                call
            }
            None => WalkCall {
                slots: self.model.slots(&self.states, &slots)?,
                rows: self.model.pass_rows(&lm_rows)?,
                graph: None,
                used: 0,
            },
        };
        self.tick += 1;
        call.used = self.tick;
        let (model, stream, scratch, states, pool) = (
            &self.model,
            &self.stream,
            &self.scratch,
            &self.states,
            &self.pool,
        );
        let recorded = if call.graph.is_none() {
            VoxModel::capture(stream, || {
                model.walk(stream, scratch, states, &call.slots, &call.rows, pool)
            })?
        } else {
            None
        };
        if recorded.is_some() {
            call.graph = self.keep_graph(recorded)?;
        }
        let (model, stream, scratch, states, pool) = (
            &self.model,
            &self.stream,
            &self.scratch,
            &self.states,
            &self.pool,
        );
        let ran = match &call.graph {
            Some(graph) => graph.launch(stream),
            None => model.walk(stream, scratch, states, &call.slots, &call.rows, pool),
        };
        self.walks.insert(seats.len(), call);
        ran?;
        for &seat in seats {
            if let Some(request) = self.requests[seat].as_mut() {
                request.walk_pending = false;
            }
        }
        Ok(())
    }

    /// **A graph just recorded, kept within the graphs' budget**: the least recently replayed graphs of the other calls
    /// are dropped until it fits the graph budget's nodes and [`GRAPHS`] graphs (their calls launch again, and record again at their next use); a graph
    /// larger than the whole budget is dropped, and its call launches. The call being run is out of the caches meanwhile,
    /// so it never drops its own.
    fn keep_graph(
        &mut self,
        captured: Option<crate::driver::ffi::GraphTemplate>,
    ) -> R<Option<RecordedGraph>> {
        let Some(template) = captured else {
            return Ok(None);
        };
        let nodes = template.nodes();
        let budget = self.model.graph_budget().nodes;
        if nodes > budget {
            return Ok(None);
        }
        while self.graph_nodes + nodes > budget || self.graphs() >= GRAPHS {
            let patch = self
                .patches
                .iter()
                .filter(|(_, call)| call.graph.is_some())
                .min_by_key(|(_, call)| call.used)
                .map(|(key, call)| (*key, call.used));
            let walk = self
                .walks
                .iter()
                .filter(|(_, call)| call.graph.is_some())
                .min_by_key(|(_, call)| call.used)
                .map(|(key, call)| (*key, call.used));
            let dropped = match (patch, walk) {
                (Some((key, at)), Some((_, walk_at))) if at <= walk_at => self
                    .patches
                    .get_mut(&key)
                    .and_then(|call| call.graph.take()),
                (_, Some((key, _))) => self.walks.get_mut(&key).and_then(|call| call.graph.take()),
                (Some((key, _)), None) => self
                    .patches
                    .get_mut(&key)
                    .and_then(|call| call.graph.take()),
                (None, None) => None,
            };
            // nothing left to drop: the new graph is the one that does not fit
            let Some(dropped) = dropped else {
                return Ok(None);
            };
            self.graph_nodes -= dropped.nodes();
        }
        // **instantiated only once the room is made** (the review of 963bbe2b8, its High 2): the card never holds a
        // replacement beside the graphs it evicts
        let graph = RecordedGraph::instantiate(template)?;
        self.graph_nodes += nodes;
        #[cfg(test)]
        {
            self.most_graph_nodes = self.most_graph_nodes.max(self.graph_nodes);
        }
        Ok(Some(graph))
    }

    /// **A reference recording** to its latent frames (`encode_reference`).
    ///
    /// # Errors
    /// Samples not whole patches, or the card's refusal.
    pub fn encode_reference(&self, samples: &[f32]) -> R<Vec<f32>> {
        self.model.encode_reference(&self.stream, samples)
    }
}

/// `floats` floats of `buffer` from float `at`.
fn read_floats(buffer: &DeviceBuffer, at: usize, floats: usize) -> R<Vec<f32>> {
    let mut bytes = vec![0u8; floats * 4];
    buffer
        .view(at * 4, bytes.len())
        .map_err(fail)?
        .read(&mut bytes)
        .map_err(fail)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}
