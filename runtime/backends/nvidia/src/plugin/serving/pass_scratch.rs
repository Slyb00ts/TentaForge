// =============================================================================
// File: pass_scratch.rs
// Description: The wide prompt word's pass scratch on a served model (the coordinator's design of 2026-12-08, ADR-0067
//              note of 2026-12-08): a record of P in the shared PoolRecords (RecordKind::PassScratch), taken with a
//              seat's promise where it is seated past the floor, given back as the one spare when no seat leans on it,
//              and unmapped by a room road between passes; the engine's growable step-buffer tails are its memory.
// Example: if served.promise_fits(seat, positions)?.is_none() && served.scratch_fits(seat)? { /* seated wide */ }
// =============================================================================

use tenta_pool_runtime::{
    DeviceErrors, PassScratchWords, PoolRecords, PoolRefusal, RecordAsk, RecordCaps, RecordDevice,
    RecordMapped, RecordResize, RecordRule, RecordSlot, RunKind, Short, TakeOutcome,
};

use super::{ServedModel, StepEngine};
use crate::engine::EngineError;
use crate::engine::staged_reads::StagingCut;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::RoomRun;

/// **The cuts a staged prompt's windows are tried at, least cut first**: a head group stages the stored history again, so
/// more groups are taken only where `P` lacks the records of fewer, and half the windows (at least two launches' parts,
/// `STAGED_PARTS_A_LAUNCH`) before twice the groups: they only shorten how far the copies run ahead (the 3090's 32K
/// beside the 31B's drafter: 178 MB free, four groups through eight windows 169 MB).
const STAGING_CUTS: [StagingCut; 7] = [
    StagingCut::WHOLE,
    StagingCut {
        groups: 1,
        windows: 8,
    },
    StagingCut {
        groups: 2,
        windows: 16,
    },
    StagingCut {
        groups: 2,
        windows: 8,
    },
    StagingCut {
        groups: 4,
        windows: 16,
    },
    StagingCut {
        groups: 4,
        windows: 8,
    },
    StagingCut {
        groups: 8,
        windows: 8,
    },
];

/// **A served model's pass scratch**: the bytes its engine states for each offered word past the floor, and the shared
/// record table its one region is accounted in.
pub(crate) struct ServedScratch {
    words: PassScratchWords,
    records: PoolRecords,
}

/// **The pass scratch's memory behind the shared [`RecordDevice`]**: the engine's tails, each map a grant of the
/// workspace's account beside the promises' hold ([`crate::engine::take_ring_room`], the rule every record of `P` is taken
/// by).
struct ScratchDevice<'a, E> {
    engine: &'a mut E,
    words: &'a PassScratchWords,
    account: Option<&'a tenta_cache::device_ledger::Account>,
    slack: u64,
}

impl<E> DeviceErrors for ScratchDevice<'_, E> {
    type Error = EngineError;

    fn pool_refusal(refusal: PoolRefusal) -> EngineError {
        EngineError(refusal.to_string())
    }

    fn is_ordinary_busy(_error: &EngineError) -> bool {
        false
    }

    fn torn(error: EngineError) -> EngineError {
        error
    }
}

impl<E: StepEngine> ScratchDevice<'_, E> {
    /// Maps the tails for the widest word `reserve` bytes hold, beside the promises' hold.
    fn map(&mut self, reserve: u64) -> Result<RecordMapped, EngineError> {
        let rows = self.words.pass_rows(reserve);
        let growth = reserve.saturating_sub(self.engine.pass_scratch_mapped());
        let mut failed = None;
        let engine = &mut *self.engine;
        let mapped =
            crate::engine::take_ring_room(self.account, growth, self.slack, || {
                match engine.map_pass_scratch(rows) {
                    Ok(mapped) => mapped,
                    Err(error) => {
                        failed = Some(error);
                        false
                    }
                }
            });
        if let Some(error) = failed {
            return Err(error);
        }
        Ok(if mapped {
            RecordMapped::Mapped
        } else {
            RecordMapped::NeedsRoom {
                short: Short::Device,
            }
        })
    }
}

impl<E: StepEngine> RecordDevice for ScratchDevice<'_, E> {
    fn map_record(&mut self, ask: RecordAsk<'_>) -> Result<RecordMapped, EngineError> {
        self.map(ask.reserve)
    }

    fn resize_record(&mut self, ask: RecordResize<'_>) -> Result<RecordMapped, EngineError> {
        self.map(ask.reserve)
    }

    fn unmap_record(&mut self, _slot: RecordSlot) -> Result<u64, EngineError> {
        self.engine.unmap_pass_scratch()
    }

    fn zero_record(&mut self, _slot: RecordSlot) -> Result<(), EngineError> {
        self.engine.zero_pass_scratch()
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// **Opens the pass scratch record** where the engine's step buffers grow past a floor under the one byte budget and
    /// the pool offers its seats words past it (asked at the seal after the budget's hold), and says the bytes a seating
    /// at each offered word takes from `P` on a start line. Nothing otherwise.
    pub(crate) fn open_pass_scratch(&mut self) {
        if self.budget.is_none() {
            return;
        }
        let Some(words) = self
            .engine
            .pass_scratch_words(&self.seats.offered_words())
            .filter(|words| !words.is_empty())
        else {
            return;
        };
        println!(
            "tenta-backend-nvidia pass_scratch {} rows_mapped={} record=P",
            words.line(),
            self.prompt_pass_rows()
        );
        self.scratch = Some(ServedScratch {
            words,
            records: PoolRecords::new(1, RecordCaps::ONE_BUDGET, RecordRule::default()),
        });
    }

    /// **The rows one pass carries now**: the engine's widest, cut to the pass scratch's rows mapped where it has one.
    pub(crate) fn prompt_pass_rows(&self) -> usize {
        self.engine
            .pass_scratch_rows()
            .map_or(self.max_rows, |rows| rows.min(self.max_rows))
    }

    /// **Takes the pass scratch for the seats that lean on it** (asked right after a wide word's promise fits, the seat
    /// seated at it): nothing where no seat leans or the region holds the widest word already; else the region is taken or
    /// grown, the free top extents of the pool given back for it once where the budget lacks the room. `false` with nothing
    /// taken where it still lacks it: the caller takes the promise back and the seat is tried at a narrower word.
    ///
    /// # Errors
    /// A device refusal that is not for room.
    pub(crate) fn scratch_fits(&mut self) -> NvidiaResult<bool> {
        let Some(word) = self.seats.wide_scratch_word() else {
            return Ok(true);
        };
        if self.scratch.is_none() {
            return Ok(true);
        }
        self.scratch_room_for(word, None)
    }

    /// **Takes the pass scratch for a chunk run's wide passes of up to `rows` rows** (ABI 72 group 48, the Stream engine's
    /// wide pass): the region taken or grown for the narrowest word that holds them, else for each narrower stated word,
    /// widest first (the run then passes at that word's rows), the free top extents of the pool given back once for each
    /// where the budget lacks the room. `false` with nothing taken where there is no record or no word finds room: the
    /// run's chunks then run a pass each, the same bits a row. Given back by [`Self::give_run_scratch`].
    ///
    /// A run of Qwen4-35B-A3B's 8K prompt on a 3090's default start found no room for the 2,048-row word beside its
    /// promise and ran 64 passes of the floor's 128 rows, 3.3 s, where the room held the 1,024-row word.
    ///
    /// **Beside a host store each word's room comes by the records' road** ([`Self::room_for_records`]) before a narrower
    /// word is tried: the run's seat (`writes`, the position its run writes from) spills its own oldest blocks below its
    /// keep tail (the widest word's tail: one pass's writes and the block it begins inside) and the idle seats give
    /// theirs, so a lone prompt past the card runs at the widest word, each pass making its own room
    /// (`chunk_run::joined_run`). Qwen4-35B-A3B's 32K prompt on a 3090's default start has about 1.0 GB of `P`; its
    /// 2,048-row word takes 726 MB and its promise 2,100 blocks of 327,680 bytes, so the run's every block never fits
    /// beside the word, and the word's room is the prompt's own history past its tail. `growth` is the card blocks the run's
    /// admission backed past what its seat holds (its first chunk's), which no cut gives back: taken, the run's first pass
    /// found its room gone and the run answered `PARTIAL` (the 98K needle after a 32K prompt).
    ///
    /// **A word is kept only where the run's first pass at it has its blocks beside the region**
    /// ([`Self::first_pass_has_room`]): a prompt at zero has no history to spill for them, so where cached prefixes hold the
    /// rest of the card a word that took what was free left its first pass none, and the client was answered an error (a
    /// 7.3K prompt behind twelve others on one 3090: 761 MB free, 726 of them the scratch's). The region then goes back and
    /// the next narrower word is tried.
    ///
    /// # Errors
    /// A device refusal that is not for room, or the road's (a cut refused once the table moved is torn).
    pub(crate) fn take_run_scratch(
        &mut self,
        rows: usize,
        writes: &[(usize, usize)],
        growth: usize,
    ) -> NvidiaResult<bool> {
        let Some(scratch) = self.scratch.as_ref() else {
            return Ok(false);
        };
        let stated: Vec<usize> = scratch
            .words
            .words()
            .iter()
            .map(|(word, _)| *word)
            .collect();
        let holding = stated
            .iter()
            .position(|word| *word >= rows)
            .unwrap_or(stated.len().saturating_sub(1));
        for &word in stated.get(..=holding).unwrap_or_default().iter().rev() {
            if !self.scratch_room_for(word, Some((writes, growth)))? {
                continue;
            }
            match self.first_pass_has_room(rows.min(word), writes) {
                Ok(true) => return Ok(true),
                short => {
                    self.give_run_scratch()?;
                    self.give_back_pass_scratch(false)?;
                    short?;
                }
            }
        }
        Ok(false)
    }

    /// **Whether a run's first pass of `rows` rows has its card blocks beside the scratch it holds**, made by the road its
    /// admission made its first chunk's (`Self::admit_blocks_from`): the seat's own oldest blocks spilled where it has any.
    /// `false` where the card lacks them, an ordinary `BUSY` with nothing written. Always where the pool has no host store:
    /// the run's every block is admitted there.
    ///
    /// # Errors
    /// A refusal that is not for room.
    fn first_pass_has_room(
        &mut self,
        rows: usize,
        writes: &[(usize, usize)],
    ) -> NvidiaResult<bool> {
        if !self.seats.card_spills() || writes.is_empty() {
            return Ok(true);
        }
        let runs: Vec<RoomRun> = writes
            .iter()
            .map(|&(seat, first)| (seat, first, first + rows, RunKind::Prompt))
            .collect();
        match self.admit_blocks_from(&runs) {
            Ok(()) => Ok(true),
            Err(refusal) if crate::engine::pool_device::ordinary_busy(&refusal) => Ok(false),
            Err(refusal) => Err(refusal),
        }
    }

    /// **`body` with no pass scratch to lend** (the card tests' reference): every chunk runs in the floor's passes.
    #[cfg(test)]
    pub(crate) fn with_no_scratch<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        let scratch = self.scratch.take();
        let answered = body(self);
        self.scratch = scratch;
        answered
    }

    /// **The rows one pass of a prompt chunk of `rows` rows may carry now**: the floor's, or more where the engine runs wide
    /// passes and `P` lends the scratch out of what is free beside the promises: the narrowest word that holds the chunk,
    /// else a narrower one. **Nothing makes room for it**: no block is given back or spilled, no cached prefix goes and
    /// nothing is waited for, as a chunk crosses while others write. A region mapped already is taken as it stands. The
    /// caller releases it ([`Self::give_run_scratch`]); as the spare it goes back to `P` on the first room road that asks.
    ///
    /// **Nothing is mapped for it while a seat's row maps a store slot**: every word of decode rows gives the spare back
    /// then, for the blocks that come back from the store, so the region would be mapped and unmapped at every chunk.
    /// Beside a 29K prompt of Qwen4-35B-A3B on one 3090 that was one wait of 267 ms where the floor's passes had 153
    /// (`evidence/TF-P02-140/nvidia-publication-without-waiting-20261225.md`).
    ///
    /// # Errors
    /// A device refusal that is not for room.
    pub(crate) fn lent_pass_rows(&mut self, rows: usize) -> NvidiaResult<usize> {
        let floor = self.prompt_pass_rows();
        if rows <= floor || !self.images_run_as_text() || self.engine.wide_pass_rows().is_none() {
            return Ok(floor);
        }
        // a span by layers holds its wide rows for good
        if !self.engine.runs_wide_runs() {
            let Some(scratch) = self.scratch.as_ref() else {
                return Ok(floor);
            };
            let words: Vec<usize> = scratch
                .words
                .words()
                .iter()
                .map(|(word, _)| *word)
                .collect();
            let holding = words
                .iter()
                .position(|word| *word >= rows)
                .unwrap_or(words.len().saturating_sub(1));
            let mapped = self.engine.pass_scratch_mapped();
            let mapped_only = self.seats.rows_in_the_store();
            let mut lent = false;
            for &word in words.get(..=holding).unwrap_or_default().iter().rev() {
                let bytes = self
                    .scratch
                    .as_ref()
                    .map_or(0, |scratch| scratch.words.bytes_at(word));
                if mapped_only && bytes > mapped {
                    continue;
                }
                if self.take_scratch_for(word)? {
                    lent = true;
                    break;
                }
            }
            if !lent {
                return Ok(floor);
            }
        }
        Ok(self.engine.wide_pass_rows().unwrap_or(floor).max(floor))
    }

    /// **The run's pass scratch released once its passes ran, kept mapped as the spare** (ruling 2's hysteresis, as
    /// [`Self::settle_pass_scratch`] keeps it): the next run of the prompt takes it with no map. Unmapping it after every
    /// run left the card idle 84 ms a 2,048-row pass of Qwen4-35B-A3B's 120K prompt on the GB10 (36 tails created, mapped,
    /// unmapped and released). The spare goes back to `P` on every room road (`give_back_spares`, a promise's
    /// [`Self::give_back_pass_scratch`]).
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub(crate) fn give_run_scratch(&mut self) -> NvidiaResult<()> {
        let Some(scratch) = self.scratch.as_mut() else {
            return Ok(());
        };
        let mut device = ScratchDevice {
            engine: &mut self.engine,
            words: &scratch.words,
            account: None,
            slack: 0,
        };
        scratch
            .records
            .give_pass_scratch(&mut device, true)
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        Ok(())
    }

    /// The take of the region for `word` ([`Self::take_scratch_for`]), the free top extents of the pool given back once
    /// for it where the budget lacks the room, or for a chunk run beside a host store (`run`, the run's `writes` and its
    /// admitted growth) the records' road in their place ([`Self::room_for_records`]): whether it is held now.
    fn scratch_room_for(
        &mut self,
        word: usize,
        run: Option<(&[(usize, usize)], usize)>,
    ) -> NvidiaResult<bool> {
        if self.take_scratch_for(word)? {
            return Ok(true);
        }
        let wanted = self
            .scratch
            .as_ref()
            .map_or(0, |scratch| scratch.words.bytes_at(word))
            .saturating_sub(self.engine.pass_scratch_mapped());
        if wanted == 0 || !self.seats.in_extents() {
            return Ok(false);
        }
        // a run beside a host store cuts by the records' road alone, which keeps the blocks its admission backed below
        // the cut: a bare give of the top extents took them (a 98K prompt's first pass found its room gone, `PARTIAL`)
        let Some((writes, growth)) = run.filter(|_| self.seats.card_spills()) else {
            let in_flight = self.pool_in_flight();
            let mut device = self.engine.pool_device(in_flight);
            self.seats
                .shared_mut()
                .give_back_kv_for(&mut device, wanted, 0, true)?;
            return self.take_scratch_for(word);
        };
        let slack = self.engine.one_budget_fixed_slack();
        let held_ahead = self.account().map_or(0, |account| account.held_ahead());
        let asked = crate::engine::ring_room_asked(wanted, held_ahead, slack);
        if let Some(why) = self.room_for_records(asked, writes, growth)? {
            eprintln!(
                "tenta-backend-nvidia pass_scratch_room=held-back word={word} reason={why} free={}",
                tenta_pool_runtime::budget_free(self.account())
            );
            return Ok(false);
        }
        self.take_scratch_for(word)
    }

    /// **The room a record of `asked` bytes of `P` takes, by the pool's own road** (the staging windows' and a chunk run's
    /// pass scratch): the top extents given back, the blocks held in them moved below ([`Self::record_room_beside`]);
    /// what that leaves short, the idle seats pushed out first ([`Self::push_out_for_records`]), then the seats' blocks
    /// spilled below their keep tails ([`Self::spill_for_records`]), each followed by the cut again. `writes` are the seats
    /// of the word asking and the positions they write from, kept on the card; `growth` the card blocks the word's
    /// admission promised them past what they hold, which no cut gives back. Answers the reason work on the card or a
    /// landing still holds the room, `None` where the road ran (the record's take says whether it holds).
    ///
    /// # Errors
    /// A device refusal that is not for room, or the road's (a cut refused once the table moved is torn).
    pub(crate) fn room_for_records(
        &mut self,
        asked: u64,
        writes: &[(usize, usize)],
        growth: usize,
    ) -> NvidiaResult<Option<&'static str>> {
        // (a table that promises from the card keeps the card blocks its promises still take below any cut: the seat's own
        // rings beside its attached prefix. The spills count them kept, so the cut that follows reaches the floor the
        // record needs; and the word's admitted growth stays, whatever the keep tails count of it)
        let taken = self.seats.card_taken();
        let kept = |served: &Self| {
            served
                .blocks_kept_on_card()
                .max(served.seats.held_anywhere().saturating_add(growth))
                + taken
        };
        let short = |served: &Self| tenta_pool_runtime::budget_free(served.account()) < asked;
        let mut held_back = self.record_room_beside(asked, kept(self))?;
        if held_back.is_none() && short(self) {
            held_back = self.push_out_for_records(asked, kept(self), writes)?;
            if held_back.is_none() {
                held_back = self.record_room_beside(asked, kept(self))?;
            }
        }
        if held_back.is_none() && short(self) {
            let beside = kept(self).saturating_sub(self.blocks_kept_on_card());
            held_back = self.spill_for_records(asked, writes, beside)?;
            if held_back.is_none() {
                held_back = self.record_room_beside(asked, kept(self))?;
            }
        }
        Ok(held_back)
    }

    /// One take of the region for `word` (the shared `take_pass_scratch`): whether it is held now.
    fn take_scratch_for(&mut self, word: usize) -> NvidiaResult<bool> {
        let slack = self.engine.one_budget_fixed_slack();
        let account = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.clone());
        let Some(scratch) = self.scratch.as_mut() else {
            return Ok(true);
        };
        let bytes = scratch.words.bytes_at(word);
        let parts = scratch.words.parts(word);
        let mut device = ScratchDevice {
            engine: &mut self.engine,
            words: &scratch.words,
            account: account.as_deref(),
            slack,
        };
        let taken = scratch
            .records
            .take_pass_scratch(&mut device, &parts, (bytes, bytes))
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        Ok(matches!(taken, TakeOutcome::Taken { .. }))
    }

    /// **The region goes back as the one spare where no seat leans on it any more** (a seat's first decode run or its
    /// release ended the last lean): released, kept mapped, a later wide seating taking it with no map. Nothing otherwise.
    pub(crate) fn settle_pass_scratch(&mut self) {
        if self.seats.wide_scratch_word().is_some() {
            return;
        }
        let Some(scratch) = self.scratch.as_mut() else {
            return;
        };
        if scratch
            .records
            .pass_scratch()
            .is_some_and(|(_, _, held)| held)
        {
            let mut device = ScratchDevice {
                engine: &mut self.engine,
                words: &scratch.words,
                account: None,
                slack: 0,
            };
            let _ = scratch.records.give_pass_scratch(&mut device, true);
        }
    }

    /// **Gives the pass scratch's region back to `P`** (a room road between passes): the spare always; a region seats lean
    /// on only where `revoke`, every lean ended first (their remaining chunks run at the floor's passes, the same bits a
    /// row). Answers whether bytes came back.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub(crate) fn give_back_pass_scratch(&mut self, revoke: bool) -> NvidiaResult<bool> {
        let Some(scratch) = self.scratch.as_mut() else {
            return Ok(false);
        };
        let held = scratch
            .records
            .pass_scratch()
            .is_some_and(|(_, _, held)| held);
        if held && !revoke {
            return Ok(false);
        }
        if held {
            self.seats.end_leans();
        }
        let mut device = ScratchDevice {
            engine: &mut self.engine,
            words: &scratch.words,
            account: None,
            slack: 0,
        };
        let freed = scratch
            .records
            .give_pass_scratch(&mut device, false)
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        if freed > 0 {
            eprintln!("tenta-backend-nvidia pass_scratch_given_back bytes={freed} revoked={held}");
        }
        Ok(freed > 0)
    }

    /// **Maps the staging windows for a seat promised past the card** (ADR-0069 amendment of 2026-12-09), a record of `P`
    /// beside the blocks, taken in the room beside the promises' hold. **Where the budget lacks it the record's room comes
    /// by the pool's own road** (the 3090's 120K first turn after two cached 64K turns, 1,952 s in place against 161 s
    /// with the cache off: the windows found the card held by the seat's own attached prefix): the top extents given back,
    /// the blocks held in them moved below ([`Self::record_room_beside`]); what that leaves short, **the idle seats pushed
    /// out first** (`SeatPool::push_out_idle_seats`, waited for: the 120K after a burst of 32 clients found 1,331 card
    /// blocks held by eleven idle seats, every lane below its keep tail, 2,763.9 s in place against 161.5 s), then the
    /// seats' blocks spilled below their keep tails, the asker's attached prefix among them, whose written-through blocks
    /// are committed to their copies with no copy ([`Self::spill_for_records`], `SeatPool::commit_landed_copies`), each
    /// followed by the cut again. As vLLM 0.34 hands a cached block out before a live request waits, an idle context and a
    /// cached prefix give way first. Nothing taken where it still lacks it or work on the card holds the blocks: the seat's
    /// passes read the store in place until a later pass of its prompt takes them ([`Self::retake_staging_windows`]), and
    /// the line says so once (`name`). **The windows are as large as the staging prompts' reach asks** (a window one split
    /// of its longest row, the records its most splits; a whole history's window the history the word reads through
    /// `through`, a later word past it mapping it again larger: `StagedWindows::reach_for`), and where `P` still lacks them after the road, its heads are
    /// attended in head groups, each staging the history again, through fewer windows ([`STAGING_CUTS`]) (smaller records: a lone 32K prompt
    /// beside the 31B's drafter on one 3090 staged where it read in place). `writes` are the seats of the word asking and the positions they write from, kept
    /// on the card as the step records' road keeps them; `growth` the card blocks the word's admission promised them past
    /// what they hold (a run of several chunks passes the keep tails), which no cut gives back.
    ///
    /// # Errors
    /// A device refusal that is not for room, or the road's (a cut refused once the table moved is torn).
    pub(crate) fn take_staging_windows(
        &mut self,
        name: bool,
        writes: &[(usize, usize)],
        (growth, through): (usize, usize),
    ) -> NvidiaResult<()> {
        let reach = self.staging_reach(through);
        let finest = STAGING_CUTS[STAGING_CUTS.len() - 1];
        let bytes = self.engine.staging_windows_bytes(reach, StagingCut::WHOLE);
        if bytes == 0 || self.engine.staging_windows_hold(reach, finest) {
            return Ok(());
        }
        if self.map_staging_windows(reach, StagingCut::WHOLE)? {
            return Ok(());
        }
        // the pass scratch's spare goes first: the staged prompt's runs take it again by spilling their own oldest blocks,
        // where kept it left a 98K prompt after a 32K one reading its history in place
        if self.give_back_pass_scratch(false)?
            && self.map_staging_windows(reach, StagingCut::WHOLE)?
        {
            return Ok(());
        }
        let mut held_back = None;
        if self.seats.in_extents() {
            let slack = self.engine.one_budget_fixed_slack();
            let held_ahead = self.account().map_or(0, |account| account.held_ahead());
            let asked = crate::engine::ring_room_asked(bytes, held_ahead, slack);
            held_back = self.room_for_records(asked, writes, growth)?;
            if held_back.is_none() {
                for cut in STAGING_CUTS {
                    if self.map_staging_windows(reach, cut)? {
                        if name && cut != StagingCut::WHOLE {
                            eprintln!(
                                "tenta-backend-nvidia staged_pass=cut groups={} windows={} reach={reach} bytes={}",
                                cut.groups,
                                cut.windows,
                                self.engine.staging_windows_mapped()
                            );
                        }
                        return Ok(());
                    }
                }
            }
        }
        if name {
            eprintln!(
                "tenta-backend-nvidia staged_pass=in-place reason={} bytes={bytes} reach={reach} free={}",
                held_back.unwrap_or("no-room-for-the-windows"),
                tenta_pool_runtime::budget_free(self.account())
            );
        }
        Ok(())
    }

    /// **The windows' map for a prompt reaching `reach` positions, cut by `cut`, in the room beside the promises'
    /// hold**, nothing given back: whether they are mapped.
    ///
    /// # Errors
    /// A device refusal that is not for room.
    fn map_staging_windows(&mut self, reach: usize, cut: StagingCut) -> NvidiaResult<bool> {
        let bytes = self.engine.staging_windows_bytes(reach, cut);
        let slack = self.engine.one_budget_fixed_slack();
        let account = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.clone());
        let mut failed = None;
        let engine = &mut self.engine;
        let mapped =
            crate::engine::take_ring_room(account.as_deref(), bytes, slack, || {
                match engine.map_staging_windows(reach, cut) {
                    Ok(mapped) => mapped,
                    Err(error) => {
                        failed = Some(error);
                        false
                    }
                }
            });
        match failed {
            Some(error) => Err(NvidiaRefusal::NotComputed(error.0)),
            None => Ok(mapped),
        }
    }

    /// **A later pass of a staged prompt takes the windows its reservation could not** (work on the card held the blocks
    /// then, or the room was short), **and a prompt whose history the room road has spilled becomes a staged one**
    /// ([`Self::stages_its_prompt`]): asked once a prompt word's admissions hold and before its pass, `writes` the word's
    /// prompt seats and the positions their chunks write from (no spill moves those blocks off the card), `reaches` every
    /// seat of the word and the position it was admitted through (the blocks it grows by stay below any cut, so no
    /// mapping of the word is refused after the windows' road moved: a run's admission backed them all).
    ///
    /// # Errors
    /// As [`Self::take_staging_windows`].
    pub(crate) fn retake_staging_windows(
        &mut self,
        writes: &[(usize, usize)],
        reaches: &[(usize, usize)],
        through: usize,
    ) -> NvidiaResult<()> {
        for &(seat, _) in writes {
            if self.stages_its_prompt(seat) {
                self.staging_prompts.insert(seat);
            }
        }
        let finest = STAGING_CUTS[STAGING_CUTS.len() - 1];
        let held = self.engine.staging_windows_mapped() > 0
            && self
                .engine
                .staging_windows_hold(self.staging_reach(through), finest);
        if held
            || !writes
                .iter()
                .any(|(seat, _)| self.staging_prompts.contains(seat))
        {
            return Ok(());
        }
        let growth = self.seats.batch_growth(reaches)?;
        self.take_staging_windows(false, writes, (growth, through))
    }

    /// **The reach the staging windows are mapped at for a word whose passes read through `through`**: the staging
    /// prompts' longest promise, as the engine's windows take it (`StepEngine::staging_windows_reach`).
    fn staging_reach(&self, through: usize) -> usize {
        let promised = self
            .staging_prompts
            .iter()
            .filter_map(|&seat| self.seats.promised_positions().get(seat).copied())
            .max()
            .unwrap_or(0);
        self.engine.staging_windows_reach(promised, through)
    }

    /// **The staging windows go back to `P` where no seat promised past the card still writes its prompt** (asked at a
    /// word's start, before its promise, and at a settle ahead of need before the fill-back, which takes the room they
    /// leave): a seat past its prompt reads its decode rows in place and stages nothing.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    pub(crate) fn settle_staging_windows(&mut self) -> NvidiaResult<()> {
        let staging: Vec<usize> = self.staging_prompts.iter().copied().collect();
        for seat in staging {
            if !self.stages_its_prompt(seat) {
                self.staging_prompts.remove(&seat);
            }
        }
        if self.engine.staging_windows_mapped() == 0 || !self.staging_prompts.is_empty() {
            return Ok(());
        }
        self.engine
            .unmap_staging_windows()
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        Ok(())
    }

    /// **Whether `seat`'s prompt stages its stored history** (ADR-0069 amendment of 2026-12-09): promised past the card,
    /// or, on an engine that joins a lone prompt's chunks into wide passes beside a host store, promised more than `P`
    /// holds beside the widest word's pass scratch and its state page: its runs take that word by spilling its own oldest
    /// blocks (`Self::take_run_scratch`), so its passes read a stored history. Read in place, Qwen4-35B-A3B's 32K prompt
    /// on one 3090 (2,100 blocks of 327,680 bytes beside 726 MB of scratch in a `P` of 1.18 GB) ran its 2,048-row passes
    /// past 12K positions in 1.6 to 2.9 s where they ran in 0.45 s, 21.9 s in all where 8.4 s without the store. **A
    /// promised seat whose history the room road already spilled stages too** (eight 8K clients on that card: the later
    /// prompts' 256-row chunks read their spilled blocks in place).
    pub(crate) fn stages_its_prompt(&self, seat: usize) -> bool {
        let promised = self.seats.promised_blocks(seat) > self.seats.held_blocks(seat);
        if self.seats.promised_past_the_card(seat)
            || (promised && self.seats.history_in_the_store(seat))
        {
            return true;
        }
        let (Some(scratch), Some(budget)) = (self.scratch.as_ref(), self.budget.as_ref()) else {
            return false;
        };
        if !self.seats.card_spills() || self.engine.wide_pass_rows().is_none() {
            return false;
        }
        let widest = scratch.words.words().last().map_or(0, |(_, bytes)| *bytes);
        let promised = self.seats.promised_blocks(seat) as u64 * budget.block_bytes;
        promised + widest + self.engine.state_page_bytes() > budget.reach()
    }

    /// **Seat `seat`'s prompt staged as one promised past the card's is** (the store card tests: a seat whose promise the
    /// card holds stages nothing on its own): named a staging prompt and the windows taken for its promise, its blocks
    /// from `from` kept on the card. Answers the windows' bytes mapped; a word's settle ahead of need gives them back.
    ///
    /// # Errors
    /// As [`Self::take_staging_windows`].
    #[cfg(test)]
    pub(crate) fn stage_prompt_of(&mut self, seat: usize, from: usize) -> NvidiaResult<u64> {
        self.staging_prompts.insert(seat);
        self.take_staging_windows(false, &[(seat, from)], (0, usize::MAX))?;
        Ok(self.engine.staging_windows_mapped())
    }

    /// **The bytes of the pass scratch's spare** (mapped, no seat leaning on it): room a room road gives back on demand.
    pub(crate) fn pass_scratch_spare_bytes(&self) -> u64 {
        self.scratch
            .as_ref()
            .and_then(|scratch| scratch.records.pass_scratch())
            .filter(|(_, _, held)| !held)
            .map_or(0, |_| self.engine.pass_scratch_mapped())
    }
}
