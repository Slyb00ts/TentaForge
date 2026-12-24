// =============================================================================
// File: nano_stops.rs
// Description: A prompt pass over rows of Nano seats that stops between two of its layers and goes on with the same bits.
// Example: while !session.walk_pass(&[rows], &[0], Some(Instant::now() + budget))? { session.step_pass(&round, true)?; }
// =============================================================================

use super::super::residual::AsideRows;
use super::{NanoSession, NanoTurn, RowToken, SeatRows, invalid, rows_of};
use crate::driver::Event;
use crate::emitter::kernels::nemochonk::block::MOST_TOKENS;
use crate::engine::EngineError;
use crate::nano_attention::PICKS;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_execution_artifact::nemochonk_branches;

/// The kinds of layers, by their mixer and their feed-forward branch.
const KINDS: usize = 6;

/// What a pass costs beside its rows, in rows, against one of up to twice as many.
const PASS_ROWS: usize = 256;

/// The sizes of a pass that have times of their own: from a power of two of rows to the next one.
const SIZES: usize = MOST_TOKENS.ilog2() as usize + 1;

/// The rows of the pass in which a layer was last timed, and what the layer took the card.
type Timed = Option<(usize, Duration)>;

/// The time of each kind of layer in a pass of each size, from its last ones. A pass of a few rows runs other kernels than
/// one of many, so the time of one does not foretell the other's.
#[derive(Clone, Copy, Default)]
struct Pace([[Timed; SIZES]; KINDS]);

fn kind(layer: usize) -> usize {
    nemochonk_branches(layer).map_or(0, |(sparse, branch)| {
        KINDS / 2 * usize::from(sparse) + (branch as usize).min(KINDS / 2 - 1)
    })
}

impl Pace {
    fn size(rows: usize) -> usize {
        (rows.max(1).ilog2() as usize).min(SIZES - 1)
    }

    /// `spent` of a pass of `timed` rows, for one of `rows` of the same size.
    fn scaled(spent: Duration, timed: usize, rows: usize) -> Duration {
        spent.mul_f64((PASS_ROWS + rows) as f64 / (PASS_ROWS + timed) as f64)
    }

    /// A slower time counts at once and a faster one by a quarter. A card at its power limit runs one layer faster behind a
    /// pause than it runs each of several in a row, and a turn that ends late holds every decoding client.
    fn timed(&mut self, layer: usize, rows: usize, spent: Duration) {
        let last = &mut self.0[kind(layer)][Self::size(rows)];
        let before = last.map(|(timed, before)| Self::scaled(before, timed, rows));
        let faster = before.map_or(Duration::ZERO, |before| before.saturating_sub(spent));
        *last = Some((rows, spent + faster * 3 / 4));
    }

    /// What a layer of the kind takes in a pass of `rows`, from its last time in one of that size. Without one it is no more
    /// than the time of the next larger size, or than that of the next smaller one for as many times the rows.
    fn of(&self, kind: usize, rows: usize) -> Option<Duration> {
        let (smaller, others) = self.0[kind].split_at(Self::size(rows));
        if let Some((timed, spent)) = others[0] {
            return Some(Self::scaled(spent, timed, rows));
        }
        let larger = others.iter().flatten().next().map(|(_, spent)| *spent);
        larger.or_else(|| {
            let (timed, spent) = smaller.iter().flatten().next_back()?;
            Some(spent.mul_f64(rows as f64 / (*timed).max(1) as f64))
        })
    }

    /// How many of `layers` a pass of `rows` ends within `left`. A kind that was never timed runs alone, so that it is, and
    /// only where the dearest one would end. Before any was timed nothing is known to end.
    fn layers(&self, left: Duration, rows: usize, layers: Range<usize>) -> usize {
        let times: [_; KINDS] = std::array::from_fn(|kind| self.of(kind, rows));
        let Some(dearest) = times.iter().flatten().max().copied() else {
            return 0;
        };
        let mut times = layers.map(|layer| times[kind(layer)]).peekable();
        if times.next_if(Option::is_none).is_some() {
            return usize::from(dearest <= left);
        }
        let ends = times
            .map_while(|time| time)
            .scan(Duration::ZERO, |sum, time| {
                *sum += time;
                Some(*sum)
            });
        ends.take_while(|end| *end <= left).count()
    }
}

/// A pass between two of its layers. Its rows and streams stay in the block scratch, which no decode row uses.
struct Stopped {
    aside: AsideRows,
    next: usize,
    /// The seat, the first position and the rows of each run.
    runs: Vec<[usize; 3]>,
    /// The words of its rows as its layers left them, which every pass that is queued clears.
    faults: Vec<u8>,
}

/// The stopped pass of a stage, and what its layers cost.
#[derive(Default)]
pub(super) struct Stops {
    stopped: Option<Stopped>,
    pace: Pace,
    /// What opening a pass that may stop took last, a row.
    opening: Duration,
    /// The ends of the layers of a turn, and its start first.
    ends: Vec<Event>,
}

impl NanoSession {
    /// Forget the pass that stands between two of its layers, where it has rows of the seat.
    pub(super) fn leave_pass(&mut self, seat: usize) {
        let named = |pass: &mut Stopped| pass.runs.iter().any(|run| run[0] == seat);
        self.stops.stopped.take_if(named);
    }

    /// Whether a pass of `rows` that opens now ends its first layer within `left`.
    pub(in super::super) fn opens_within(&self, rows: usize, left: Duration) -> bool {
        let opening = self.stops.opening * u32::try_from(rows).unwrap_or(u32::MAX);
        let left = left.saturating_sub(opening);
        self.stops.pace.layers(left, rows, self.layers()) > 0
    }

    /// Run the prompt rows of one pass, a run a seat: to the end without `until`, else one layer at least and then as many
    /// as end before it. `false` where the pass stopped. Decode passes of other seats may follow, and the same rows go on
    /// from there, with the bits of a pass that never stopped. The card has run what a call with `until` queued. A seat
    /// whose pass may stop walks a copy of its record ([`Self::shadow`]), because every layer moves it. `scored` names the
    /// runs, in their order, whose last rows leave the scores that [`Self::pass_end`] has.
    ///
    /// # Errors
    /// Rows that [`Self::accepts`] refuses, some that select their keys beside others that do not, or others than the
    /// stopped ones, before any effect. A later failure fails every seat.
    pub(in super::super) fn walk_pass(
        &mut self,
        runs: &[SeatRows<'_>],
        scored: &[usize],
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let call = self.places(runs);
        let alike = call.iter().all(|[_, first, rows]| first + rows <= PICKS)
            || call.iter().all(|[_, first, _]| *first >= PICKS);
        let same = |stopped: &Stopped| stopped.runs == call;
        let named = scored.is_sorted_by(|a, b| a < b) && scored.iter().all(|run| *run < runs.len());
        if !self.accepts(runs) || !alike || !named || !self.stops.stopped.as_ref().is_none_or(same)
        {
            return Err(invalid());
        }
        let ended = self.guarded(|session| {
            session.open(runs)?;
            match session.prompt_turn(rows_of(runs)) {
                NanoTurn::Block(_) => session.walk_layers(runs, scored, until),
                pass => session
                    .decode(runs, pass, !scored.is_empty())
                    .map(|()| true),
            }
        })?;
        if ended {
            for run in runs {
                self.standing[run.seat].position += run.tokens.len();
            }
        }
        Ok(ended)
    }

    /// The seat, the first position and the rows of each run.
    fn places(&self, runs: &[SeatRows<'_>]) -> Vec<[usize; 3]> {
        let place = |run: &SeatRows<'_>| [run.seat, self.position(run.seat), run.tokens.len()];
        runs.iter().map(place).collect()
    }

    fn walk_layers(
        &mut self,
        runs: &[SeatRows<'_>],
        scored: &[usize],
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let rows = rows_of(runs);
        let Range { start, end } = self.layers();
        let mut next = match self.stops.stopped.take() {
            Some(stopped) => {
                if stopped.faults.iter().any(|&byte| byte != 0) {
                    let words = self.sparse.faults(rows)?;
                    let words = words.view(0, stopped.faults.len())?;
                    self.uploads.put(&words, &stopped.faults)?;
                }
                self.ops.take_up(stopped.aside)?;
                stopped.next
            }
            None => {
                let tokens: Vec<RowToken> =
                    runs.iter().flat_map(|run| run.tokens).copied().collect();
                let from = Instant::now();
                self.ops.open_rows(&tokens, &mut self.uploads)?;
                if until.is_some() {
                    self.card().synchronize()?;
                    self.stops.opening = from.elapsed() / u32::try_from(rows).unwrap_or(u32::MAX);
                }
                start
            }
        };
        let Some(until) = until else {
            for layer in next..end {
                self.prompt_layer(layer, rows)?;
            }
            self.close_slice(runs, scored)?;
            return Ok(true);
        };
        let mut least = 1;
        while next < end {
            let mut left = until.saturating_duration_since(Instant::now());
            if next == start {
                // these rows, and as many runs of them, may take longer than those that were timed
                left /= 2;
            }
            let turn = self.stops.pace.layers(left, rows, next..end).max(least);
            if turn == 0 {
                return self.stop(runs, next);
            }
            let turn = next..next + turn;
            self.mark(0)?;
            for layer in turn.clone() {
                self.prompt_layer(layer, rows)?;
                self.mark(layer + 1 - turn.start)?;
            }
            if turn.end == end {
                self.close_slice(runs, scored)?;
            }
            self.card().synchronize()?;
            for (layer, ends) in turn.clone().zip(self.stops.ends.windows(2)) {
                let spent = ends[1].elapsed_ms_since(&ends[0])?.max(0.);
                let spent = Duration::from_secs_f32(spent / 1e3);
                self.stops.pace.timed(layer, rows, spent);
            }
            (next, least) = (turn.end, 0);
        }
        Ok(true)
    }

    /// Put the open pass aside before the layer `next`. The card stands still.
    fn stop(&mut self, runs: &[SeatRows<'_>], next: usize) -> Result<bool, EngineError> {
        let words = self.sparse.faults(rows_of(runs))?;
        let mut faults = vec![0; words.len()];
        words.read(&mut faults)?;
        self.stops.stopped = Some(Stopped {
            aside: self.ops.put_aside()?,
            next,
            runs: self.places(runs),
            faults,
        });
        Ok(false)
    }

    /// Mark where the card stands once it has run what is queued.
    fn mark(&mut self, at: usize) -> Result<(), EngineError> {
        if at == self.stops.ends.len() {
            let end = self.card().create_event()?;
            self.stops.ends.push(end);
        }
        Ok(self.stops.ends[at].record(None)?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::MODEL;
    use super::*;

    #[test]
    fn a_turn_runs_the_layers_that_its_time_pays_for() {
        let mut pace = Pace::default();
        let ms = Duration::from_millis;
        let kinds: Vec<_> = (0..MODEL.layers).map(kind).collect();
        assert_eq!(pace.layers(ms(1000), 1024, 0..40), 0);
        // One kind is known: a turn ends before the next one, and that one runs alone.
        pace.timed(0, 1024, ms(10));
        let run = kinds.iter().take_while(|&&k| k == kinds[0]).count();
        assert_eq!(pace.layers(ms(1000), 1024, 0..40), run);
        assert_eq!(pace.layers(ms(1000), 1024, run..40), 1);
        assert_eq!(pace.layers(ms(9), 1024, run..40), 0);
        (0..40).for_each(|layer| pace.timed(layer, 1024, ms(10)));
        assert_eq!(pace.layers(ms(24), 1024, 0..40), 2);
        assert_eq!(pace.layers(ms(75), 1024, 10..14), 4);
        assert_eq!(pace.layers(ms(9), 1024, 0..40), 0);
        assert_eq!(pace.layers(ms(24), 1024, 40..40), 0);
        // A pass of a size that was never timed takes at most the time of a larger one, and at most twice that of half as
        // many rows.
        assert_eq!(pace.layers(ms(24), 64, 0..40), 2);
        assert_eq!(pace.layers(ms(39), 2048, 0..40), 1);
        // A prompt's tail of five rows between two full passes does not shorten the forecast of the second one, and a full
        // pass does not lengthen the tail's.
        let full = |pace: &Pace| pace.layers(ms(100), 2048, 0..40);
        (0..40).for_each(|layer| pace.timed(layer, 2048, ms(16)));
        assert_eq!(full(&pace), 6);
        (0..40).for_each(|layer| pace.timed(layer, 5, Duration::from_micros(500)));
        assert_eq!(full(&pace), 6);
        assert_eq!(pace.layers(ms(24), 1024, 0..40), 2);
        assert_eq!(pace.layers(ms(24), 5, 0..40), 40);
        // Behind a tail alone, no full layer is known to end.
        let mut tail = Pace::default();
        (0..40).for_each(|layer| tail.timed(layer, 5, Duration::from_micros(500)));
        assert_eq!(full(&tail), 0);
        // A faster time shortens the forecast by a quarter of what it gained, a slower one lengthens it at once.
        let mut capped = Pace::default();
        let one = |pace: &Pace, left| pace.layers(ms(left), 2048, 0..1);
        capped.timed(0, 2048, ms(20));
        capped.timed(0, 2048, ms(12));
        assert_eq!([one(&capped, 17), one(&capped, 18)], [0, 1]);
        capped.timed(0, 2048, ms(25));
        assert_eq!([one(&capped, 24), one(&capped, 25)], [0, 1]);
        // Every kind has its own time.
        let other = kinds.iter().position(|&k| k != kinds[0]).unwrap();
        pace.timed(other, 1024, ms(30));
        assert_eq!(pace.layers(ms(29), 1024, other..40), 0);
        assert_eq!(pace.layers(ms(10), 1024, 0..other), 1);
        assert!(kinds.iter().all(|&kind| kind < KINDS));
    }
}
