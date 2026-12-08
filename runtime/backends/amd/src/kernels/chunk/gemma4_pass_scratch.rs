// =============================================================================
// File: gemma4_pass_scratch.rs
// Description: A whole card's Gemma 4 lone-prompt wide wave on rows mapped as the pass scratch record of P (the
//              coordinator's design of 2026-12-08, ADR-0067 and ADR-0050 amendments of 2026-12-08): the shared
//              PoolRecords' one PassScratch region, mapped (a WaveSet of the wide wave's rows swapped in) as a grant of the
//              workspace's account when a joined pair is offered, kept as the one spare after the run and given back by
//              the pool's room roads (`give_back_spare_records`) or a trim beside another model.
// Example: if engine.promises_joined_run(seat, rows) && engine.takes_pass_scratch()? { /* the pair runs as one wave */ }
// =============================================================================

use super::*;
use crate::kernels::gemma4::{GEMMA4_WAVE_ROWS, Gemma4Engine};
use tenta_pool_runtime::{
    DeviceErrors, PassScratchWords, PoolRecords, PoolRefusal, RecordAsk, RecordCaps, RecordDevice,
    RecordMapped, RecordResize, RecordRule, RecordSlot, Short, TakeOutcome,
};

/// **A whole card's pass scratch record**: the bytes the wide wave maps past the floor word, the shared table its one
/// region is accounted in, and the grant of the workspace's account its memory holds.
pub(crate) struct Gemma4PassScratch {
    words: PassScratchWords,
    records: PoolRecords,
    /// The bytes of `P` the mapped region holds (the grant's, in the ledger's granules), zero with none.
    granted: u64,
}

impl Gemma4PassScratch {
    /// The record of an engine whose wide wave maps its rows, `None` for one that holds its widest wave whole.
    pub(crate) fn of(engine: &Gemma4Engine) -> Option<Self> {
        let (rows, bytes) = engine.wide_bytes()?;
        let words = PassScratchWords::new(GEMMA4_WAVE_ROWS, [(rows, bytes)]);
        (!words.is_empty()).then(|| Self {
            words,
            records: PoolRecords::new(1, RecordCaps::ONE_BUDGET, RecordRule::default()),
            granted: 0,
        })
    }

    /// The start line's words: `floor=<rows> <word>=<bytes>`.
    pub(crate) fn line(&self) -> String {
        self.words.line()
    }
}

/// **The pass scratch's memory behind the shared [`RecordDevice`]**: the engine's [`crate::kernels::gemma4::WaveSet`]
/// of the wide wave's rows, each map a grant of the workspace's account (a card test's engine with no account maps
/// it uncharged).
struct ScratchCard<'a> {
    engine: &'a mut Gemma4Engine,
    context: &'a crate::submit::NativeContext,
    ledger: Option<&'a crate::memory::PoolLedger>,
    granted: &'a mut u64,
}

impl DeviceErrors for ScratchCard<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        io::Error::other(refusal.to_string())
    }

    fn is_ordinary_busy(_error: &io::Error) -> bool {
        false
    }

    fn torn(error: io::Error) -> io::Error {
        error
    }
}

impl ScratchCard<'_> {
    /// Maps the wide wave's rows for `bytes` of `P`: a grant first, the buffers placed against it; a want of room where
    /// the account or the card has none.
    fn map(&mut self, bytes: u64) -> io::Result<RecordMapped> {
        let short = RecordMapped::NeedsRoom {
            short: Short::Device,
        };
        let Some(ledger) = self.ledger else {
            self.engine.map_wide(self.context, None)?;
            return Ok(RecordMapped::Mapped);
        };
        let Ok(grant) = ledger.request(bytes) else {
            return Ok(short);
        };
        match self.engine.map_wide(self.context, Some(ledger.holding())) {
            Ok(()) => {
                *self.granted = grant.bytes();
                ledger.mapped(grant);
                eprintln!(
                    "tenta-backend-amd pass_scratch_mapped bytes={}",
                    *self.granted
                );
                Ok(RecordMapped::Mapped)
            }
            Err(error) => {
                ledger.cancelled(grant);
                if error.kind() == io::ErrorKind::OutOfMemory {
                    Ok(short)
                } else {
                    Err(error)
                }
            }
        }
    }
}

impl RecordDevice for ScratchCard<'_> {
    fn map_record(&mut self, ask: RecordAsk<'_>) -> io::Result<RecordMapped> {
        self.map(ask.reserve)
    }

    /// One word past the floor: a region is never resized.
    fn resize_record(&mut self, ask: RecordResize<'_>) -> io::Result<RecordMapped> {
        Err(io::Error::other(format!(
            "a resize of Gemma 4's pass scratch {:?}",
            ask.slot
        )))
    }

    /// The wide set swapped out and dropped (each buffer parked until the card retires it), its grant given back as
    /// each piece is retired beside another workspace, at once alone on the card.
    fn unmap_record(&mut self, _slot: RecordSlot) -> io::Result<u64> {
        let Some(set) = self.engine.unmap_wide() else {
            return Ok(0);
        };
        let granted = std::mem::take(self.granted);
        let mut credited = 0;
        for buffer in set.into_buffers() {
            let (handle, bytes) = (buffer.handle(), buffer.size() as u64);
            let retention = std::sync::Arc::clone(buffer.retention());
            drop(buffer);
            if let Some(ledger) = self.ledger {
                let _ = ledger.give_back_parked(handle, bytes, &retention);
                credited += bytes;
            }
        }
        if let Some(ledger) = self.ledger {
            ledger.unmapped(granted.saturating_sub(credited));
        }
        let _ = self.context.retention().retire_parked();
        if let Some(ledger) = self.ledger {
            let _ = ledger.sweep();
        }
        Ok(granted)
    }

    /// The wave writes its rows before it reads them; the maxima and the split's counters are left zero by their own
    /// protocol.
    fn zero_record(&mut self, _slot: RecordSlot) -> io::Result<()> {
        Ok(())
    }
}

/// What one take of the record answered.
enum Took {
    /// The program holds no record: its scratch holds the widest wave whole.
    NoRecord,
    /// The region is held for the run.
    Held,
    /// Nothing taken: the account or the card is short of `wanted` bytes, or a chained pass reads the rows.
    Short { wanted: u64 },
}

impl NativePrefillEngine {
    /// **Takes the pass scratch for a lone prompt's wide wave** (asked where a joined pair is offered, after its rings'
    /// promise): `true` where the program holds no record or the region is held now (mapped, or the spare taken), the
    /// free top extents of the pool given back for it once where the budget lacks the room; `false` with nothing taken
    /// where it still lacks it, and the pair's words run one a pass, the same bits a row.
    ///
    /// # Errors
    ///
    /// A card that refuses a map that is not for room, a wait or an unmap.
    pub(crate) fn takes_pass_scratch(&mut self) -> io::Result<bool> {
        for asked in 0..2 {
            match self.take_pass_scratch_once()? {
                Took::NoRecord | Took::Held => return Ok(true),
                Took::Short { wanted } => {
                    if asked > 0 || wanted == 0 || self.pool.extents.is_none() {
                        return Ok(false);
                    }
                    let (spill_reach, whole) =
                        (self.pool.spill_jobs.card_reach(), self.whole_on_one_card());
                    let (pool, mut device) =
                        crate::kernels::schedule::AmdPoolEngine::pool_parts(self);
                    let given = pool.give_back_kv_for(
                        &mut tenta_pool_runtime::Paired::new(
                            &mut device.arenas,
                            &mut device.compute,
                        ),
                        wanted,
                        spill_reach,
                        whole,
                    )?;
                    if given == 0 {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(false)
    }

    /// One take of the region for the wide word (the shared `take_pass_scratch`).
    fn take_pass_scratch_once(&mut self) -> io::Result<Took> {
        let context = self.runner.context().clone();
        let ledger = self.pool_ledger.clone();
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Ok(Took::NoRecord);
        };
        let (Some(scratch), Some(engine)) = (part.scratch.as_mut(), part.engine.as_mut()) else {
            return Ok(Took::NoRecord);
        };
        let Gemma4PassScratch {
            words,
            records,
            granted,
        } = scratch;
        let Some(&(word, bytes)) = words.words().last() else {
            return Ok(Took::NoRecord);
        };
        if !engine.wide_mapped() && !engine.rows_at_rest() {
            return Ok(Took::Short { wanted: 0 });
        }
        let parts = words.parts(word);
        let wanted = ledger
            .as_ref()
            .map_or(0, |ledger| bytes.saturating_sub(ledger.available()));
        let mut card = ScratchCard {
            engine,
            context: &context,
            ledger: ledger.as_ref(),
            granted,
        };
        Ok(
            match records.take_pass_scratch(&mut card, &parts, (bytes, bytes))? {
                TakeOutcome::Taken { .. } => Took::Held,
                _ => Took::Short { wanted },
            },
        )
    }

    /// **The region goes back as the one spare** once the run that took it ended (the host's chunk run written, or
    /// refused): released and kept mapped, a later lone prompt taking it with no map. Nothing where none is held.
    pub(crate) fn settle_pass_scratch(&mut self) {
        let context = self.runner.context().clone();
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return;
        };
        let (Some(scratch), Some(engine)) = (part.scratch.as_mut(), part.engine.as_mut()) else {
            return;
        };
        let Gemma4PassScratch {
            records, granted, ..
        } = scratch;
        if records.pass_scratch().is_some_and(|(_, _, held)| held) {
            let mut card = ScratchCard {
                engine,
                context: &context,
                ledger: None,
                granted,
            };
            let _ = records.give_pass_scratch(&mut card, true);
        }
    }

    /// **Gives the pass scratch's spare back to `P`** (a room road: a map of the pool short of its budget, a trim beside
    /// another model): unmapped where no run holds it and no chained pass reads the rows. Answers the bytes given back.
    ///
    /// # Errors
    ///
    /// The card's refusal of a wait.
    pub(crate) fn give_back_pass_scratch(&mut self) -> io::Result<u64> {
        let context = self.runner.context().clone();
        let ledger = self.pool_ledger.clone();
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Ok(0);
        };
        let (Some(scratch), Some(engine)) = (part.scratch.as_mut(), part.engine.as_mut()) else {
            return Ok(0);
        };
        let Gemma4PassScratch {
            records, granted, ..
        } = scratch;
        if !records.pass_scratch().is_some_and(|(_, _, held)| !held) || !engine.rows_at_rest() {
            return Ok(0);
        }
        let mut card = ScratchCard {
            engine,
            context: &context,
            ledger: ledger.as_ref(),
            granted,
        };
        let freed = records.give_pass_scratch(&mut card, false)?;
        if freed > 0 {
            eprintln!("tenta-backend-amd pass_scratch_given_back bytes={freed}");
        }
        Ok(freed)
    }

    /// **The bytes of the pass scratch's spare** (mapped, no run holding it): room a room road gives back on demand.
    pub(crate) fn pass_scratch_spare_bytes(&self) -> u64 {
        let ProgramPart::Gemma4(part) = &self.program else {
            return 0;
        };
        part.scratch
            .as_ref()
            .filter(|scratch| {
                scratch
                    .records
                    .pass_scratch()
                    .is_some_and(|(_, _, held)| !held)
            })
            .map_or(0, |scratch| scratch.granted)
    }
}
