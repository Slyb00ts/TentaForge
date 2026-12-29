// =============================================================================
// File: nano_picks.rs
// Description: The scores of a Nano pass on its card: the model's suppressed tokens masked, then picked there.
// Example: picks.queue(several, rows)?; let [records, scores] = picks.answers(several, rows)?;
// =============================================================================

use super::{MODEL, ShortPicks, error};
use crate::driver::{Arg, DeviceBuffer, DeviceView, Function, LoadedModule, Stream, StreamKind};
use crate::emitter::kernels::greedy_pick::{greedy_pick_f32, launch_config};
use crate::engine::{EngineError, e, load_kernel, target_of};
use crate::suppressed::SuppressedMask;
use std::sync::{Arc, Mutex, PoisonError};

/// The records and the token list. Each is far below a page and the driver keeps them in one granule.
pub(super) const WORK: usize = 4096;
/// The bytes of a greedy record: `GreedyPickRepr`.
pub(super) const RECORD: usize = 16;
const COLUMNS: u32 = MODEL.vocabulary as u32;

/// The picks over the scores of a pass, which lie in the projections' scratch and stand until the next pass.
pub(super) struct CardPicks {
    /// The row of a decode row or of a prompt's last, and the rows of a pass.
    scores: DeviceBuffer,
    rows: DeviceBuffer,
    greedy: Function,
    record: DeviceBuffer,
    mask: Option<SuppressedMask>,
    /// What picks for a few rows without their scores.
    short: Option<ShortPicks>,
    /// The tokens that it masks.
    pub(super) suppressed: Vec<u32>,
    /// It takes its turn after the default stream, which every projection runs on. The lock keeps the picks `Sync`.
    stream: Mutex<Stream>,
    _modules: Vec<Arc<LoadedModule>>,
}

impl CardPicks {
    /// `scores` is an alias of the projections' scratch, whose owner outlives the picks.
    pub(super) fn bind(
        scores: DeviceBuffer,
        rows: DeviceBuffer,
        short: Option<ShortPicks>,
    ) -> Result<Self, EngineError> {
        let most = rows.len() / (4 * MODEL.vocabulary);
        if scores.len() != 4 * MODEL.vocabulary || rows.len() != most * scores.len() {
            return Err("invalid Nano score row".into());
        }
        let card = scores.card();
        let target = target_of(card)?;
        let mut modules = Vec::new();
        Ok(Self {
            greedy: load_kernel(card, e(greedy_pick_f32(target))?, &mut modules)?,
            record: card.alloc(most * RECORD)?,
            mask: None,
            short,
            suppressed: Vec::new(),
            stream: Mutex::new(card.create_stream(StreamKind::blocking())?),
            _modules: modules,
            scores,
            rows,
        })
    }

    /// The tokens that no later pick answers.
    pub(super) fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.mask = SuppressedMask::load(self.scores.card(), tokens, (0, COLUMNS))?;
        self.suppressed = tokens.to_vec();
        self.short.as_ref().map_or(Ok(()), |own| own.hush(tokens))
    }

    /// Where the scores of a pass lie, those of `several` rows or of a row alone.
    fn scored(&self, several: bool) -> &DeviceBuffer {
        if several { &self.rows } else { &self.scores }
    }

    /// Mask the scores that a pass queued, and queue the greedy pick of every row behind them.
    pub(super) fn queue(&self, several: bool, rows: usize) -> Result<(), EngineError> {
        let scores = self.scored(several);
        if let Some(mask) = &self.mask {
            let stream = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
            mask.apply(scores, rows as u32, &stream)?;
        }
        let launch = launch_config(rows as u32).ok_or("Nano greedy launch")?;
        let args = [Arg::Ptr(scores), Arg::Ptr(&self.record), Arg::U32(COLUMNS)];
        self.greedy
            .launch(launch.grid, launch.block, 0, &args, None)
            .map_err(error)
    }

    /// Whether [`Self::queue_records`] takes a pass of so many rows.
    pub(super) fn shortens(&self, rows: usize) -> bool {
        self.short.as_ref().is_some_and(|own| own.takes(rows))
    }

    /// The most rows that [`Self::shortens`].
    pub(super) fn short_rows(&self) -> usize {
        self.short.as_ref().map_or(0, ShortPicks::most)
    }

    /// Queue the greedy pick of each of a few `readouts` without its scores.
    pub(super) fn queue_records(
        &self,
        readouts: &DeviceView<'_>,
        rows: usize,
    ) -> Result<(), EngineError> {
        let short = self.short.as_ref().ok_or("no short Nano codes")?;
        short.queue(readouts, rows, &self.record)
    }

    /// The records of the queued picks, as the words of `GreedyPickRepr`, and the scores that they are of.
    pub(super) fn answers(
        &self,
        several: bool,
        rows: usize,
    ) -> Result<[DeviceBuffer; 2], EngineError> {
        let scores = self.scored(several).alias(0, rows * 4 * MODEL.vocabulary)?;
        Ok([self.record.alias(0, rows * RECORD)?, scores])
    }
}
