// =============================================================================
// File: nano_stops.rs
// Description: A prompt pass over rows of Nano seats that stops between two of its operators and goes on with the
//              same bits.
// Example: while !session.walk_pass(&[rows], &[0], Some(Instant::now() + budget))? { session.step_pass(&round, true)?; }
// =============================================================================

use super::super::Answers;
use super::super::residual::{AsideRows, ResidualSource};
use super::{NanoSession, NanoTurn, RowToken, SeatRows, StateKept, invalid, rows_of};
use crate::driver::Event;
use crate::engine::EngineError;
use crate::nano_attention::PICKS;
use std::time::{Duration, Instant};
use tenta_schedule::nemochonk::{BlockTimes, Clock, WalkRows, feed_forward};

/// What a pass costs beside its rows, in rows, against one of up to twice as many.
const PASS_ROWS: usize = 256;

/// How the clock numbers an operator. On the GB10 a pass of 2,048 rows takes 6 to 8 ms for a recurrent mixer, 28 for one that
/// attends, 14 for the experts and 7 for a dense feed-forward. Stops between whole layers, of 13 to 43 ms, left 20 of the 80
/// ms that a prompt was offered beside decode rows.
const fn numbered((id, feeds): ResidualSource) -> usize {
    if feeds { feed_forward(id) } else { id }
}

/// A pass between two of its operators. Its rows and streams stay in the block scratch, which no decode row uses, and so do the
/// router's scores of a layer whose experts are still to run.
struct Stopped {
    aside: AsideRows,
    /// The operators that it has run.
    ran: usize,
    /// The seat, the first position and the rows of each run.
    runs: Vec<[usize; 3]>,
    /// The words of its rows as its layers left them, which every pass that is queued clears.
    faults: Vec<u8>,
}

/// So many rows, as a time is divided by them.
fn each(rows: usize) -> u32 {
    u32::try_from(rows).unwrap_or(u32::MAX)
}

/// The stopped pass of a stage, and what its operators cost.
pub(super) struct Stops {
    stopped: Option<Stopped>,
    times: BlockTimes,
    /// What opening a pass that may stop took last, a row.
    opening: Duration,
    /// What followed the last operator of a pass that may stop, for one whose rows leave no scores and one whose do.
    closing: [Duration; 2],
    /// What the prediction head took last behind such a pass, a row, and whether the pass that ended last was one.
    reading: Duration,
    limited: bool,
    /// The ends of the operators of a call, and its start first.
    ends: Vec<Event>,
}

impl Stops {
    /// Whether a pass stands between two of its operators.
    pub(super) const fn is_open(&self) -> bool {
        self.stopped.is_some()
    }
}

impl Default for Stops {
    fn default() -> Self {
        Self {
            stopped: None,
            times: BlockTimes::over(PASS_ROWS),
            opening: Duration::ZERO,
            closing: [Duration::ZERO; 2],
            reading: Duration::ZERO,
            limited: false,
            ends: Vec::new(),
        }
    }
}

impl NanoSession {
    /// The head reads the rows of a pass next: when it begins, where the pass had a limit.
    pub(super) fn reading_begins(&mut self) -> Result<Option<Instant>, EngineError> {
        if !std::mem::take(&mut self.stops.limited) {
            return Ok(None);
        }
        self.card().synchronize()?;
        Ok(Some(Instant::now()))
    }

    /// The head has read so many rows since then, which the next pass with a limit leaves time for.
    pub(super) fn reading_ends(
        &mut self,
        from: Option<Instant>,
        rows: usize,
    ) -> Result<(), EngineError> {
        if let Some(from) = from {
            self.card().synchronize()?;
            self.stops.reading = from.elapsed() / each(rows);
        }
        Ok(())
    }

    /// Forget the passes that stand between two of their operators and have rows of the seat.
    pub(super) fn leave_pass(&mut self, seat: usize) {
        let named = |pass: &mut Stopped| pass.runs.iter().any(|run| run[0] == seat);
        self.stops.stopped.take_if(named);
        self.leave_slices(seat);
    }

    /// Whether a pass over `runs` that opens now ends its first operator within `left`.
    pub(in super::super) fn opens_within(&self, runs: &[SeatRows<'_>], left: Duration) -> bool {
        let rows = self.pass_rows(runs);
        let opening = self.stops.opening * each(rows.count);
        let left = left.saturating_sub(opening);
        self.stops
            .times
            .ends_within(self.layers().start, rows, left)
    }

    /// Run the prompt rows of one pass, a run a seat: to the end without `until`, else one operator at least and then as many
    /// as end before it. `false` where the pass stopped. Decode passes of other seats may follow, and the same rows go on
    /// from there, with the bits of a pass that never stopped. The card has run what a call with `until` queued. A seat
    /// whose pass may stop walks a copy of its record ([`Self::shadow`]), because its layers move it. `scored` names the
    /// runs, in their order, whose last rows leave the scores that [`Self::pass_end`] has, and `keeps` the states that the
    /// pass keeps, one a run at the most and in the order of the runs. They stand in their copies once the pass has ended.
    ///
    /// # Errors
    /// Rows that [`Self::accepts`] refuses, some that select their keys beside others that do not, others than the
    /// stopped ones, or a state behind no row of its run, before any effect. A later failure fails every seat.
    pub(in super::super) fn walk_pass(
        &mut self,
        runs: &[SeatRows<'_>],
        (scored, keeps): (&[usize], &[StateKept]),
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let call = self.places(runs);
        let alike = call.iter().all(|[_, first, rows]| first + rows <= PICKS)
            || call.iter().all(|[_, first, _]| *first >= PICKS);
        let same = |stopped: &Stopped| stopped.runs == call;
        let named = scored.is_sorted_by(|a, b| a < b) && scored.iter().all(|run| *run < runs.len());
        let row = |kept: &StateKept| {
            let rows = runs.get(kept.run).map_or(0, |run| run.tokens.len());
            (1..=rows).contains(&kept.rows)
        };
        let kept = keeps.is_sorted_by(|a, b| a.run < b.run) && keeps.iter().all(row);
        let same = self.stops.stopped.as_ref().is_none_or(same);
        if !self.accepts(runs) || !alike || !named || !kept || !same {
            return Err(invalid());
        }
        // the state behind the last row of a run is the seat's behind the pass
        let (behind, inside): (Vec<_>, Vec<_>) = keeps
            .iter()
            .copied()
            .partition(|kept| kept.rows == runs[kept.run].tokens.len());
        let ended = self.guarded(|session| {
            let pass = session.prompt_turn(rows_of(runs));
            session.open(runs, session.prompt_order(pass), &inside)?;
            match pass {
                NanoTurn::Block(_) => session.walk_layers(runs, (scored, &inside), until),
                pass => {
                    let answers = if scored.is_empty() {
                        Answers::Nothing
                    } else {
                        Answers::Scores
                    };
                    session.decode(runs, pass, answers, false).map(|()| true)
                }
            }
        })?;
        if ended {
            for kept in behind {
                let seat = runs[kept.run].seat;
                self.guarded(|session| session.seats.keep(seat, kept.copy, None))?;
            }
            for run in runs {
                self.standing[run.seat].position += run.tokens.len();
            }
        }
        Ok(ended)
    }

    /// What tells the time of a pass over `runs`.
    fn pass_rows(&self, runs: &[SeatRows<'_>]) -> WalkRows {
        WalkRows::of(
            runs.iter()
                .map(|run| (self.position(run.seat), run.tokens.len())),
        )
    }

    /// The seat, the first position and the rows of each run.
    fn places(&self, runs: &[SeatRows<'_>]) -> Vec<[usize; 3]> {
        let place = |run: &SeatRows<'_>| [run.seat, self.position(run.seat), run.tokens.len()];
        runs.iter().map(place).collect()
    }

    fn walk_layers(
        &mut self,
        runs: &[SeatRows<'_>],
        (scored, inside): (&[usize], &[StateKept]),
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let inside: Vec<_> = inside
            .iter()
            .map(|kept| (runs[kept.run].seat, kept.copy))
            .collect();
        let rows = rows_of(runs);
        let operators = self.ops.operators();
        // Where the host chooses the experts of a decode row, its scores take the place of those that a stopped layer waits for.
        let whole = !self.ops.experts.chooses();
        let mut ran = match self.stops.stopped.take() {
            Some(stopped) => {
                if stopped.faults.iter().any(|&byte| byte != 0) {
                    let words = self.sparse.faults(rows)?;
                    let words = words.view(0, stopped.faults.len())?;
                    self.uploads.put(&words, &stopped.faults)?;
                }
                self.ops.take_up(stopped.aside)?;
                stopped.ran
            }
            None => {
                let tokens: Vec<RowToken> =
                    runs.iter().flat_map(|run| run.tokens).copied().collect();
                let from = Instant::now();
                self.ops.open_rows(&tokens, &mut self.uploads)?;
                if until.is_some() {
                    self.card().synchronize()?;
                    self.stops.opening = from.elapsed() / each(rows);
                }
                0
            }
        };
        // A copy, because an operator takes the whole session.
        let mut times = self.stops.times;
        let told = self.pass_rows(runs);
        let mut clock = until.map(|_| Clock::begins(until, told, &mut times, Instant::now()));
        let scores = usize::from(!scored.is_empty());
        let first = ran;
        if clock.is_some() {
            self.mark(0)?;
        }
        while let Some(&own) = operators.get(ran) {
            let number = numbered(own);
            if let Some(clock) = &mut clock {
                while let Some(mark) = clock.awaited(number) {
                    let took = self.waited(mark)?;
                    clock.ends(Instant::now(), Some(took));
                }
                if ran + 1 == operators.len() {
                    clock.closes_in(self.stops.closing[scores] + self.stops.reading * each(rows));
                }
                if !clock.holds(number, ran == first || whole && own.1) {
                    break;
                }
            }
            self.prompt_operator(own, rows, &inside)?;
            if let Some(clock) = &mut clock {
                self.mark(ran + 1 - first)?;
                clock.runs(number, ran + 1 - first);
            }
            ran += 1;
        }
        let ended = ran == operators.len();
        self.stops.limited = ended && clock.is_some();
        if ended {
            self.close_slice(runs, scored)?;
        }
        if let Some(mut clock) = clock {
            while let Some(mark) = clock.oldest() {
                let took = self.waited(mark)?;
                clock.ends(Instant::now(), Some(took));
            }
            let from = Instant::now();
            self.card().synchronize()?;
            if ended {
                self.stops.closing[scores] = from.elapsed();
            }
            self.stops.times = times;
        }
        if ended {
            Ok(true)
        } else {
            self.stop(runs, ran)
        }
    }

    /// Put the open pass aside behind the `ran` operators that it has run. The card stands still.
    fn stop(&mut self, runs: &[SeatRows<'_>], ran: usize) -> Result<bool, EngineError> {
        let words = self.sparse.faults(rows_of(runs))?;
        let mut faults = vec![0; words.len()];
        words.read(&mut faults)?;
        self.stops.stopped = Some(Stopped {
            aside: self.ops.put_aside()?,
            ran,
            runs: self.places(runs),
            faults,
        });
        Ok(false)
    }

    /// Wait for an operator's end, and answer what it took the card.
    pub(super) fn waited(&self, mark: usize) -> Result<Duration, EngineError> {
        let ends = &self.stops.ends;
        ends[mark].synchronize()?;
        let took = ends[mark].elapsed_ms_since(&ends[mark - 1])?.max(0.);
        Ok(Duration::from_secs_f32(took / 1e3))
    }

    /// Mark where the card stands once it has run what is queued.
    pub(super) fn mark(&mut self, at: usize) -> Result<(), EngineError> {
        if at == self.stops.ends.len() {
            let end = self.card().create_event()?;
            self.stops.ends.push(end);
        }
        Ok(self.stops.ends[at].record(None)?)
    }
}
