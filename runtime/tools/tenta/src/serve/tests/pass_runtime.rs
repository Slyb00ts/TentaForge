//! **A one-shot composition's passes share one serving runtime** (`bench`, `gate`, `run`).
//!
//! Reported from the Apple session on Qwen 3.8 27B: `tenta bench --prompt 512 --repeat 1` was
//! refused its counted pass, "the key and value pool has room for 19 more blocks and this request
//! may need 35", and passed with `--prefix-reuse off`. Each pass built a serving runtime of its own,
//! so the prefix cache's tree that indexed what the warm-up published went with the warm-up's
//! runtime while the device kept the published blocks: the counted pass could neither attach that
//! prefix nor give it back, and a pool cut for one prompt had no room left for it. The tree lives as
//! long as the composition now, as it lives as long as `serve`'s server.
//!
//! The executor below keeps a pool of sixteen-position blocks the way `BlockTable` does: every
//! block counts its holders (seats and published prefixes), a seat's write takes free blocks, a
//! promise is net of what the seat holds, and a published prefix holds the seat's first blocks until
//! it is dropped. Its rows follow a rule of the token and the position, so a pass that reuses a
//! prefix answers what a cold pass answers.

use super::*;

/// The positions one block holds, as every pooled backend in this tree cuts them.
const BLOCK: usize = tenta_serving::prefix_cache::SHARED_BLOCK_TOKENS;

/// **A block pool behind the seats, shared with published prefixes.**
#[derive(Debug)]
struct PooledExecutor {
    declarations: BackendDeclarations,
    versions: PinnedVersions,
    /// Whether a seat can be cut back to any position (a dense model) or only to nothing (a hybrid
    /// model, whose prefixes then carry a recurrent snapshot page of their own).
    rewinds: bool,
    /// The snapshot pages a hybrid model's prefixes may hold.
    snapshot_pages: usize,
    /// How many holders each block of the pool has.
    holders: Vec<u32>,
    /// Per seat: the positions written and the blocks mapped, in order.
    seats: Vec<(usize, Vec<usize>)>,
    /// Per seat: the positions promised.
    promised: Vec<usize>,
    /// The published prefixes: handle, positions and the blocks they hold.
    published: Vec<(u64, usize, Vec<usize>)>,
    /// What one prompt chunk costs the device, wherever it runs.
    chunk_delay: Duration,
    /// Whether the executor runs a call of several seats' chunks ahead of their own prefills
    /// (ABI 30 group 31, as the AMD backend does), holding each result for the seat's `prefill`.
    batched_prefill: bool,
    /// The chunks a batched call ran, each with the row it answers, for the seat's own `prefill`.
    held: Vec<(tenta_serving::execute::PrefillChunk, Option<Vec<f32>>)>,
}

impl PooledExecutor {
    fn over(pool_blocks: usize, rewinds: bool) -> Self {
        Self {
            declarations: declarations_for(1).expect("the declarations of one seat"),
            versions: versions(),
            rewinds,
            snapshot_pages: 4,
            holders: vec![0; pool_blocks],
            seats: vec![(0, Vec::new())],
            promised: vec![0],
            published: Vec::new(),
            chunk_delay: Duration::ZERO,
            batched_prefill: false,
            held: Vec::new(),
        }
    }

    /// The executor of `seats` seats over one pool, as a server's or `bench --clients`' (a seat each client).
    fn with_seats(pool_blocks: usize, rewinds: bool, seats: usize) -> Self {
        Self {
            declarations: declarations_for(u32::try_from(seats).expect("a seat count"))
                .expect("the declarations of the seats"),
            seats: vec![(0, Vec::new()); seats],
            promised: vec![0; seats],
            ..Self::over(pool_blocks, rewinds)
        }
    }

    /// The executor whose chunks each cost `delay` and run in batched prefill calls ahead of the
    /// seat's own prefill, as a backend that declares `prefill_rows` runs them.
    fn batched(pool_blocks: usize, rewinds: bool, delay: Duration) -> Self {
        Self {
            chunk_delay: delay,
            batched_prefill: true,
            ..Self::over(pool_blocks, rewinds)
        }
    }

    /// One chunk on the device: its cost, its positions written, its row when it decides.
    fn run_chunk(
        &mut self,
        seat: usize,
        tokens: &[u32],
        first_position: u64,
        decide_next_token: bool,
    ) -> ServingResult<Option<Vec<f32>>> {
        std::thread::sleep(self.chunk_delay);
        let end = first_position as usize + tokens.len();
        self.write(seat, end)?;
        Ok(decide_next_token
            .then(|| Self::rule_row(tokens.last().copied().unwrap_or(0), end as u64 - 1)))
    }

    fn seat(&self, slot: RequestSlotId) -> ServingResult<usize> {
        let seat = slot.get() as usize;
        if seat < self.seats.len() {
            return Ok(seat);
        }
        Err(ServingRefusal::ConcurrencyNotDeclared {
            admitted: 1,
            asked: slot.get(),
        })
    }

    fn free(&self) -> usize {
        self.holders.iter().filter(|held| **held == 0).count()
    }

    fn give_back(&mut self, block: usize) {
        if let Some(held) = self.holders.get_mut(block) {
            *held = held.saturating_sub(1);
        }
    }

    /// The seat's region grows to `positions`, taking free blocks; a dry pool inside a step is the
    /// refusal a backend answers.
    fn write(&mut self, seat: usize, positions: usize) -> ServingResult<()> {
        let needed = positions.div_ceil(BLOCK);
        while self.seats[seat].1.len() < needed {
            let Some(block) = self.holders.iter().position(|held| *held == 0) else {
                return Err(ServingRefusal::KvPoolExhausted {
                    wanted_blocks: 0,
                    room_blocks: 0,
                });
            };
            self.holders[block] = 1;
            self.seats[seat].1.push(block);
        }
        self.seats[seat].0 = self.seats[seat].0.max(positions);
        Ok(())
    }

    /// The row after `token` at `position`: a function of the two alone, never the end of sequence.
    fn rule_row(token: u32, position: u64) -> Vec<f32> {
        let peak = (u64::from(token) * 3 + position) % (SPELLINGS.len() as u64 - 1);
        let mut values: Vec<f32> = (0..SPELLINGS.len())
            .map(|index| 2.0 - 0.25 * index as f32)
            .collect();
        values[peak as usize] = 2.078;
        values
    }
}

impl ModelStepExecutor for PooledExecutor {
    fn declarations(&self) -> &BackendDeclarations {
        &self.declarations
    }

    // this executor runs no batch: nothing is ever prepared for a seat
    fn holds_prepared_pick(&self, _slot: RequestSlotId) -> bool {
        false
    }

    fn holds_prepared_step(&self, _slot: RequestSlotId) -> bool {
        false
    }

    fn open_request(&mut self, _slot: RequestSlotId, _drafts: bool) {}

    fn stands_ahead(&self, _slot: RequestSlotId) -> bool {
        false
    }

    fn take_ahead(&mut self, _slot: RequestSlotId) -> Option<tenta_serving::execute::BatchedStep> {
        None
    }

    fn vocabulary(&self) -> u32 {
        u32::try_from(SPELLINGS.len()).unwrap_or(u32::MAX)
    }

    fn versions(&self) -> PinnedVersions {
        self.versions.clone()
    }

    fn seats_rewind(&self) -> bool {
        self.rewinds
    }

    fn truncate_seat(&mut self, slot: RequestSlotId, positions: usize) -> ServingResult<()> {
        let seat = self.seat(slot)?;
        if !self.rewinds && positions != 0 && positions < self.seats[seat].0 {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "cutting a hybrid seat back",
                reason: "a seat that cannot rewind is cut back whole or not at all".to_owned(),
            });
        }
        let keep = positions.div_ceil(BLOCK);
        while self.seats[seat].1.len() > keep {
            if let Some(block) = self.seats[seat].1.pop() {
                self.give_back(block);
            }
        }
        self.seats[seat].0 = self.seats[seat].0.min(positions);
        Ok(())
    }

    fn reserve_seat(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
    ) -> ServingResult<Option<(usize, usize)>> {
        let seat = self.seat(slot)?;
        if positions == 0 {
            self.promised[seat] = 0;
            return Ok(None);
        }
        let promised_elsewhere: usize = (0..self.seats.len())
            .filter(|other| *other != seat)
            .map(|other| {
                self.promised[other]
                    .div_ceil(BLOCK)
                    .saturating_sub(self.seats[other].1.len())
            })
            .sum();
        let room = self.free().saturating_sub(promised_elsewhere);
        let wanted = positions
            .div_ceil(BLOCK)
            .saturating_sub(self.seats[seat].1.len());
        if wanted > room {
            return Ok(Some((wanted, room)));
        }
        self.promised[seat] = positions;
        Ok(None)
    }

    fn held_blocks(&self, slot: RequestSlotId) -> usize {
        self.seats
            .get(slot.get() as usize)
            .map_or(0, |(_, blocks)| blocks.len())
    }

    fn pool_blocks(&self) -> Option<usize> {
        Some(self.holders.len())
    }

    fn kv_pool_figures(&self) -> Option<(u64, u64)> {
        Some((self.holders.len() as u64, self.free() as u64))
    }

    fn shares_prefixes(&self) -> bool {
        true
    }

    fn snapshot_store(&self) -> Option<tenta_serving::prefix_cache::SnapshotStore> {
        (!self.rewinds).then_some(tenta_serving::prefix_cache::SnapshotStore {
            page_bytes: 1 << 20,
            pages: self.snapshot_pages,
            grid: CHUNK_TOKENS,
            in_pass: false,
            cut_exact: false,
            row_by_row: false,
        })
    }

    fn publish_prefix(
        &mut self,
        slot: RequestSlotId,
        positions: usize,
        handle: u64,
        _owner: tenta_serving::execute::RequestIdentity,
        _scope: u32,
    ) -> ServingResult<bool> {
        let seat = self.seat(slot)?;
        let stands = self.seats[seat].0;
        // A handle the host already published is refused, as the backends refuse it.
        if self.published.iter().any(|(held, _, _)| *held == handle) {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "publishing a prefix",
                reason: "a prefix handle the host already published".to_owned(),
            });
        }
        if positions == 0 || !positions.is_multiple_of(BLOCK) || positions > stands {
            return Ok(false);
        }
        // A snapshot stands at exactly where the seat stands, and takes a page.
        if !self.rewinds && (positions != stands || self.published.len() >= self.snapshot_pages) {
            return Ok(false);
        }
        let blocks = self.seats[seat].1[..positions / BLOCK].to_vec();
        for block in &blocks {
            self.holders[*block] += 1;
        }
        self.published.push((handle, positions, blocks));
        Ok(true)
    }

    fn attach_prefix(
        &mut self,
        slot: RequestSlotId,
        handle: u64,
        positions: usize,
        _owner: tenta_serving::execute::RequestIdentity,
    ) -> ServingResult<usize> {
        let seat = self.seat(slot)?;
        if !self.seats[seat].1.is_empty() {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "attaching a prefix",
                reason: "the seat holds positions".to_owned(),
            });
        }
        let Some((_, held, blocks)) = self
            .published
            .iter()
            .find(|(held, _, _)| *held == handle)
            .cloned()
        else {
            return Ok(0);
        };
        if positions > held || (!self.rewinds && positions != held) {
            return Ok(0);
        }
        let attached = blocks[..positions.div_ceil(BLOCK)].to_vec();
        for block in &attached {
            self.holders[*block] += 1;
        }
        self.seats[seat] = (positions, attached);
        Ok(positions)
    }

    fn drop_prefix(&mut self, handle: u64) -> ServingResult<bool> {
        let Some(at) = self
            .published
            .iter()
            .position(|(held, _, _)| *held == handle)
        else {
            return Ok(false);
        };
        let (_, _, blocks) = self.published.remove(at);
        for block in blocks {
            self.give_back(block);
        }
        Ok(true)
    }

    fn prefix_holding(&self, slot: RequestSlotId, handle: Option<u64>) -> Option<(usize, usize)> {
        let last_holder = |blocks: &[usize]| {
            blocks
                .iter()
                .filter(|block| self.holders[**block] == 1)
                .count()
        };
        let handle_frees = handle
            .and_then(|handle| self.published.iter().find(|(held, _, _)| *held == handle))
            .map_or(0, |(_, _, blocks)| last_holder(blocks));
        let seat_frees = self
            .seats
            .get(slot.get() as usize)
            .map_or(0, |(_, blocks)| last_holder(blocks));
        Some((handle_frees, seat_frees))
    }

    fn prefills_rows(&self) -> bool {
        self.batched_prefill
    }

    fn prepare_prefill_batch(
        &mut self,
        chunks: &[tenta_serving::execute::PrefillChunk],
    ) -> ServingResult<usize> {
        if !self.batched_prefill {
            return Ok(0);
        }
        for chunk in chunks {
            let seat = self.seat(chunk.slot)?;
            let row = self.run_chunk(seat, &chunk.tokens, chunk.first_position, chunk.decides)?;
            self.held.push((chunk.clone(), row));
        }
        Ok(chunks.len())
    }

    fn prefill(
        &mut self,
        slot: RequestSlotId,
        tokens: &[u32],
        first_position: u64,
        decide_next_token: bool,
    ) -> ServingResult<Option<Vec<f32>>> {
        let seat = self.seat(slot)?;
        // A chunk a batched call already ran is taken without a dispatch, as the backends take it
        // (by its seat, position, tokens and decision; where its prompt ends moves no answer).
        if let Some(at) = self.held.iter().position(|(chunk, _)| {
            chunk.slot == slot
                && chunk.first_position == first_position
                && chunk.tokens == tokens
                && chunk.decides == decide_next_token
        }) {
            return Ok(self.held.remove(at).1);
        }
        self.run_chunk(seat, tokens, first_position, decide_next_token)
    }

    fn decode(
        &mut self,
        slot: RequestSlotId,
        token: u32,
        position: u64,
    ) -> ServingResult<Vec<f32>> {
        let seat = self.seat(slot)?;
        self.write(seat, position as usize + 1)?;
        Ok(Self::rule_row(token, position))
    }

    fn token_bytes(&self, token: u32) -> ServingResult<Vec<u8>> {
        SPELLINGS
            .get(token as usize)
            .map(|spelling| spelling.to_vec())
            .ok_or(ServingRefusal::ExecutorRefused {
                subject: "a token's bytes",
                reason: format!("token {token} is outside this vocabulary"),
            })
    }

    fn is_end_of_sequence(&self, token: u32) -> bool {
        token == END_OF_SEQUENCE
    }

    fn last_device_occupancy(&self) -> Option<Duration> {
        None
    }
}

/// The prompt `bench --prompt 512` repeats: two prefill chunks, published whole.
fn bench_prompt() -> Vec<usize> {
    (0..2 * CHUNK_TOKENS).map(|index| 1 + index % 5).collect()
}

const PREDICT: usize = 8;

/// **The pool a one-shot command cuts for its own prompt**: the blocks one cold pass is promised
/// (the prompt, the prefill padding and the top-up quantum, held to its reach) and not one more.
fn one_prompt_pool(prompt: usize) -> usize {
    (prompt + CHUNK_TOKENS).div_ceil(BLOCK)
}

/// `bench`'s passes: `passes` times the one prompt through one resident composition, as
/// [`crate::run_bench`] serves them, each pass's own answer.
fn bench_passes(rewinds: bool, passes: usize) -> (Vec<Served>, Rc<RefCell<PooledExecutor>>) {
    let prompt = bench_prompt();
    let executor = Rc::new(RefCell::new(PooledExecutor::over(
        one_prompt_pool(prompt.len()),
        rewinds,
    )));
    let resident = ResidentServing::over_ports(
        ports(),
        Rc::clone(&executor) as tenta_serving::SharedExecutor,
        versions(),
        2 * prompt.len(),
    );
    let served = (0..passes)
        .map(|pass| {
            resident
                .serve_clients(
                    &prompt,
                    PREDICT,
                    Selection::Greedy,
                    DeclaredFraming::of_token_identifiers(),
                    None,
                    RequestedSampling::none(),
                    1,
                )
                .unwrap_or_else(|refused| {
                    panic!(
                        "bench pass {pass} (rewinds={rewinds}) was refused over a pool cut for \
                         its one prompt: {refused}"
                    )
                })
                .remove(0)
        })
        .collect();
    (served, executor)
}

/// **`bench` with the prefix cache on serves its counted passes over a pool cut for one prompt,
/// and they reuse what the warm-up published** — on a model whose seats rewind and on a hybrid one
/// whose prefixes carry a snapshot.
///
/// Every pass answers the cold pass's tokens; every pass after the first reuses a prefix of the
/// prompt (`prefix_reused_tokens_max` is the number `bench` reports for it); and after the last pass
/// the pool holds no block that nothing in the composition's tree or seats accounts for.
///
/// **Mutation.** Build the runtime inside [`serve_through_entry`] again (one a pass): the second
/// pass is refused "the key and value pool has room for 16 more blocks and this request may need
/// 48" (32 and 48 on the hybrid model), as the 27B's counted pass was.
#[test]
fn bench_reuses_the_warmups_prefix_and_serves_the_counted_pass_on_a_pool_cut_for_one_prompt() {
    for rewinds in [true, false] {
        let (served, executor) = bench_passes(rewinds, 3);
        let cold = served[0].answer.committed_tokens().to_vec();
        assert_eq!(cold.len(), PREDICT + 1, "rewinds={rewinds}: {cold:?}");
        assert_eq!(
            served[0].answer.reused_prefix_tokens(),
            0,
            "rewinds={rewinds}: the warm-up is cold"
        );
        for (pass, answered) in served.iter().enumerate().skip(1) {
            assert_eq!(
                answered.answer.committed_tokens(),
                cold.as_slice(),
                "rewinds={rewinds}: pass {pass} answered other tokens than the cold pass"
            );
            assert!(
                answered.answer.reused_prefix_tokens() >= CHUNK_TOKENS,
                "rewinds={rewinds}: pass {pass} reused {} tokens of the warm-up's prompt",
                answered.answer.reused_prefix_tokens()
            );
        }
        // Nothing leaked: every held block is a seat's or a published prefix's, and at most one
        // prefix of the one prompt is published.
        let executor = executor.borrow();
        assert!(
            executor.published.len() <= 1,
            "rewinds={rewinds}: {} prefixes of one prompt are held",
            executor.published.len()
        );
        let accounted: std::collections::BTreeSet<usize> = executor
            .seats
            .iter()
            .flat_map(|(_, blocks)| blocks.iter().copied())
            .chain(
                executor
                    .published
                    .iter()
                    .flat_map(|(_, _, blocks)| blocks.iter().copied()),
            )
            .collect();
        assert_eq!(
            executor.holders.len() - executor.free(),
            accounted.len(),
            "rewinds={rewinds}: the pool holds blocks nothing accounts for"
        );
    }
}

/// **A pass's report is its own**: the audit of a pass counts that pass's requests, not every
/// request the composition's runtime has served.
///
/// **Mutation.** Drop the per-pass reset of the audit in [`serve_through_entry`]: the second pass
/// reports the first pass's audit events beside its own.
#[test]
fn each_pass_of_a_resident_runtime_reports_its_own_audit() {
    let (served, _) = bench_passes(true, 3);
    for (pass, answered) in served.iter().enumerate() {
        assert_eq!(
            (answered.audit_allowed, answered.audit_denied),
            (served[0].audit_allowed, served[0].audit_denied),
            "pass {pass} reported another pass's audit"
        );
    }
}

/// What one prompt chunk costs the executor of [`bench_reports_the_prefill_a_reusing_pass_still_did`].
const CHUNK_DELAY: Duration = Duration::from_millis(40);

/// **A pass that reused a prefix reports the prefill it still did, over the tokens it prefilled**
/// — on an executor that runs every chunk in a batched prefill call ahead of the seat's own
/// prefill, as the AMD backend does (ABI 30), each chunk costing [`CHUNK_DELAY`].
///
/// Found on the card on 2026-11-12: `bench --prompt 512` with the prefix cache on reported a
/// counted pass that attached 256 tokens of the warm-up's prompt at `prefill_ms` 0.02 to 0.08,
/// and seven million prompt tokens a second. The prefill span opened at the seat's take of the
/// chunk the call had already run, so it missed every first chunk's device time: a reusing pass
/// (one chunk left) reported none of its prefill, a cold one (two chunks) only its second.
///
/// The cold warm-up prefills all 512 tokens and its span covers both chunks; each counted pass
/// prefills 256 and reuses 256, its span covering the one chunk it ran; every time to first token
/// covers its prefill span; and `bench`'s report names the two kinds apart, each a rate over the
/// tokens it prefilled.
///
/// **Mutation.** Delete the `open_prefill_spans` call before `prepare_batched_prefill` in
/// `run_packed_slice` (`tenta-serving`'s `concurrent.rs`): the reusing pass's span is
/// microseconds and the cold pass's one chunk (pass 0 then reports about 41 ms for its two chunks
/// of 40). Reopen the seat's timeline when its prompt is written: the time to first token falls
/// under the prefill span. Drop the `MeasuringTransport` around the seat's step in `concurrent.rs`:
/// the pass emitted no fragment the timeline saw, so it has no time to first token.
#[test]
fn bench_reports_the_prefill_a_reusing_pass_still_did() {
    for rewinds in [true, false] {
        let prompt = bench_prompt();
        let executor = Rc::new(RefCell::new(PooledExecutor::batched(
            one_prompt_pool(prompt.len()),
            rewinds,
            CHUNK_DELAY,
        )));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            2 * prompt.len(),
        );
        let mut report = BenchPromptReport::default();
        let mut cold_tokens = None;
        for pass in 0..3 {
            let all = resident
                .serve_clients(
                    &prompt,
                    PREDICT,
                    Selection::Greedy,
                    DeclaredFraming::of_token_identifiers(),
                    None,
                    RequestedSampling::none(),
                    1,
                )
                .unwrap_or_else(|refused| panic!("pass {pass} (rewinds={rewinds}): {refused}"));
            let answer = &all[0].answer;
            let tokens = answer.committed_tokens().to_vec();
            assert_eq!(
                *cold_tokens.get_or_insert_with(|| tokens.clone()),
                tokens,
                "rewinds={rewinds}: pass {pass} answered other tokens than the cold pass"
            );
            let phase = BenchPrompt::of_pass(&all).expect("a pass with a first token");
            let chunks = if pass == 0 { 2 } else { 1 };
            assert_eq!(
                (
                    phase.prompt_tokens,
                    phase.prefilled_tokens,
                    phase.reused_tokens
                ),
                (
                    prompt.len(),
                    chunks * CHUNK_TOKENS,
                    (2 - chunks) * CHUNK_TOKENS
                ),
                "rewinds={rewinds}: pass {pass} counted other prompt tokens"
            );
            assert!(
                phase.prefill_span >= CHUNK_DELAY * chunks as u32,
                "rewinds={rewinds}: pass {pass} ran {chunks} chunk(s) of {CHUNK_DELAY:?} each and \
                 reported a prefill of {:?}",
                phase.prefill_span
            );
            assert!(
                phase.time_to_first_token >= phase.prefill_span,
                "rewinds={rewinds}: pass {pass}'s time to first token {:?} is shorter than its \
                 prefill {:?}",
                phase.time_to_first_token,
                phase.prefill_span
            );
            if pass > 0 {
                report.observe(phase);
            }
            if pass == 0 {
                // The warm-up is the cold pass: observed too, as `--warmup 0` would count it.
                let mut cold = BenchPromptReport::default();
                cold.observe(phase);
                let lines = cold.lines(1);
                assert_eq!(lines.len(), 1, "{lines:?}");
                assert!(
                    lines[0].contains("pass_kind=cold")
                        && lines[0].contains(&format!("prefilled_tokens={}", prompt.len()))
                        && lines[0].contains("reused_prefix_tokens=0"),
                    "{lines:?}"
                );
                assert!(
                    phase.prefilled_tokens_per_second()
                        <= prompt.len() as f64 / (2.0 * CHUNK_DELAY.as_secs_f64()),
                    "rewinds={rewinds}: the cold rate is faster than its chunks ran"
                );
            }
        }
        assert_eq!(report.passes(), (0, 2), "rewinds={rewinds}");
        assert!(report.cold().is_none(), "rewinds={rewinds}");
        let reusing = report.reusing().expect("a reusing pass");
        assert!(
            reusing.prefilled_tokens_per_second()
                <= CHUNK_TOKENS as f64 / CHUNK_DELAY.as_secs_f64(),
            "rewinds={rewinds}: the reusing pass's rate {} is faster than its one chunk ran",
            reusing.prefilled_tokens_per_second()
        );
        let lines = report.lines(1);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].contains("pass_kind=reusing")
                && lines[0].contains(&format!("prefilled_tokens={CHUNK_TOKENS}"))
                && lines[0].contains(&format!("reused_prefix_tokens={CHUNK_TOKENS}"))
                && lines[0].contains("rate=prefilled-tokens-over-time-to-first-token"),
            "{lines:?}"
        );
    }
}

/// **`bench --clients N` of one prompt waits for its prefix leader as `serve` does** (Spark's GB10 run of 2026-11-20:
/// `bench --clients 8` at 512 tokens with the prefix cache on exited `a request in flight is writing 256 positions
/// this prompt begins with`): identical prompts seated at once meet the first one's publication, a wait by design;
/// the one-shot driver now advances the leader and seats the others once it publishes, so every client answers the
/// cold run's tokens.
///
/// **Mutation.** Answer the hold with the refusal again: the pass is refused.
#[test]
fn bench_clients_of_one_prompt_wait_for_their_prefix_leader() {
    for rewinds in [true, false] {
        let prompt = bench_prompt();
        let executor = Rc::new(RefCell::new(PooledExecutor::with_seats(
            one_prompt_pool(4 * prompt.len()),
            rewinds,
            4,
        )));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            2 * prompt.len(),
        );
        let clients = resident
            .serve_clients(
                &prompt,
                PREDICT,
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                None,
                RequestedSampling::none(),
                4,
            )
            .unwrap_or_else(|refused| panic!("rewinds={rewinds}: {refused}"));
        assert_eq!(clients.len(), 4);
        let first = clients[0].answer.committed_tokens().to_vec();
        for (client, served) in clients.iter().enumerate() {
            assert_eq!(
                served.answer.committed_tokens(),
                first.as_slice(),
                "rewinds={rewinds}: client {client} answered other tokens"
            );
            // the followers waited for the leader and attached what it published, not waived past it (the
            // review of 8318515df, its Low 3)
            if client > 0 {
                assert!(
                    served.answer.reused_prefix_tokens() > 0,
                    "rewinds={rewinds}: client {client} reused nothing of its leader's prefix"
                );
            }
        }
    }
}
