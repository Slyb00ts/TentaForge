// =============================================================================
// File: nano_wide.rs
// Description: A pass over more rows of one Nano prompt than a block has, whose slices read each layer's experts together
//              and which stops between two of its steps.
// Example: while !session.walk_slices(rows, true, &readouts, until)? { session.step_pass(&round, true)?; }
// =============================================================================

//! A block of 2,048 rows picks nearly every expert, so each block of a prompt reads nearly all of the banks again. A wide
//! pass takes its slices, the blocks that the rows are cut into anyway, through a layer one after the other up to the picks
//! of their experts, runs those of all rows together, and goes on slice by slice. Between two layers a slice has its three
//! streams and nothing else. No operator sees more rows than before, so a row has the bits of any other cut.
//!
//! **A step** is one slice from the experts of one layer to those of the next, or the experts of all slices. Between two
//! steps all that the pass still needs lies in places of the slices' own, so it may stand there while decode rounds run, and
//! while the prompt of another seat runs as a block of its own.

use super::super::SlicePicks;
use super::super::residual::AsideRows;
use super::{NanoSession, NanoTurn, PromptRead, SeatRows, SeatRun, StateKept, branches, invalid};
use crate::engine::EngineError;
use crate::nano_arena::products::MOST_SLICES;
use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

/// The steps between the experts of two layers, the last of them the experts'.
const STEPS: usize = MOST_SLICES + 1;
/// What a step costs beside its rows, in rows.
const STEP_ROWS: usize = 256;

/// The blocks that rows of a seat are cut into, at multiples of `width`. None of them has rows that select their keys beside
/// others that do not.
pub(in super::super) fn slices(rows: Range<usize>, width: usize) -> Vec<Range<usize>> {
    let cuts = tenta_schedule::nemochonk::prompt_cuts(rows, width).into_iter();
    cuts.flatten()
        .flat_map(super::super::context::split_selection)
        .collect()
}

/// Where a wide pass stands.
struct Walk {
    /// The operators that every slice has behind it, and the layer among them whose experts all rows have just read.
    ran: usize,
    joined: Option<usize>,
    /// How many layers' experts the pass has read, and the slices that went on from there.
    reads: usize,
    slices: usize,
    /// The slices that wait, and the picks of their rows.
    aside: Vec<Option<AsideRows>>,
    picks: SlicePicks,
}

/// A pass that stands between two of its steps.
struct Stopped {
    /// The seat, the first position and the rows.
    run: [usize; 3],
    walk: Walk,
    /// The words of its rows as its layers left them, which every pass that is queued clears.
    faults: Vec<u8>,
}

/// The rows of a step and what it took.
type Timed = (usize, Duration);

/// What each step of the wide passes took last.
#[derive(Default)]
struct Paces(Vec<Option<Timed>>);

/// What stays of the rows of a wide pass.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct Leaves<'a> {
    /// The rows whose readouts stay, and their places. The last row of a slice is among them where the head reads the pass.
    pub(in super::super) left: &'a [(usize, u64)],
    /// The address of the readout of the position before the pass, zero for none, where the head reads its rows.
    pub(in super::super) read: Option<u64>,
    /// How many rows lie before the state that the pass keeps, and its copy.
    pub(in super::super) keeps: Option<(usize, usize)>,
}

impl Paces {
    fn scaled((timed, took): Timed, rows: usize) -> Duration {
        took.mul_f64((STEP_ROWS + rows) as f64 / (STEP_ROWS + timed) as f64)
    }

    /// What a step of `rows` rows takes: from its own last time, else from the longest of its kind.
    fn of(&self, step: usize, rows: usize) -> Option<Duration> {
        let joins = |step: usize| step % STEPS == MOST_SLICES;
        let own = self.0.get(step).copied().flatten();
        let alike =
            |(other, timed): (usize, &Option<Timed>)| timed.filter(|_| joins(other) == joins(step));
        let longest = || {
            let others = self.0.iter().enumerate().filter_map(alike);
            others.map(|timed| Self::scaled(timed, rows)).max()
        };
        own.map(|timed| Self::scaled(timed, rows)).or_else(longest)
    }

    /// A slower time counts at once and a faster one by a quarter, as in `BlockTimes`.
    fn told(&mut self, (step, rows): (usize, usize), took: Duration) {
        if self.0.len() <= step {
            self.0.resize(step + 1, None);
        }
        let before = self.0[step].map_or(Duration::ZERO, |timed| Self::scaled(timed, rows));
        self.0[step] = Some((rows, took + before.saturating_sub(took) * 3 / 4));
    }
}

/// The time of a pass that may stop. The card runs one step while the host queues the next one.
struct Clock {
    until: Instant,
    /// When the last step that ended did, or the pass began.
    ended: Instant,
    /// The steps that run with their rows and marks, the oldest first.
    running: VecDeque<((usize, usize), usize)>,
}

impl Clock {
    /// The mark that has to end before a step is judged: all but the last, and the last too where a time is missing.
    fn awaited(&self, paces: &Paces, own: (usize, usize)) -> Option<usize> {
        let mut steps = self.running.iter().map(|run| run.0).chain([own]);
        let known = steps.all(|(step, rows)| paces.of(step, rows).is_some());
        let over = self.running.len() > usize::from(known);
        over.then(|| self.running[0].1)
    }

    /// Whether a step ends in time behind those that run.
    fn holds(&self, paces: &Paces, own: (usize, usize)) -> bool {
        let steps = self.running.iter().map(|run| run.0).chain([own]);
        let took = steps.map(|(step, rows)| paces.of(step, rows));
        let took = took.sum::<Option<Duration>>();
        took.is_some_and(|took| self.ended + took <= self.until)
    }

    fn ends(&mut self, paces: &mut Paces, took: Duration) {
        if let Some((own, _)) = self.running.pop_front() {
            paces.told(own, took);
            self.ended = Instant::now();
        }
    }
}

/// The wide pass of a stage that stands, and what the steps of the others took.
#[derive(Default)]
pub(super) struct Wide {
    stopped: Option<Stopped>,
    paces: Paces,
    /// The next walk fails behind so many steps, which are queued then.
    #[cfg(test)]
    fails: Option<usize>,
}

/// The rows of a wide pass, and what of them stays.
struct Rows<'a> {
    run: SeatRows<'a>,
    cuts: &'a [Range<usize>],
    /// The last row leaves its scores.
    scores: bool,
    /// The rows whose readouts go to places, and what lies before the first row that the head reads.
    left: &'a [(usize, u64)],
    read: Option<u64>,
    /// The state that the pass keeps: the slice that it lies behind some rows of, how many these are, and its copy.
    keeps: Option<(usize, StateKept)>,
}

impl NanoSession {
    /// The most slices of a pass. One where every pass is a block.
    pub(in super::super) fn most_slices(&self) -> usize {
        self.ops.weights.prompt().slices
    }

    /// Let the next wide pass, or the one that stands, fail behind `steps` more steps.
    #[cfg(test)]
    pub(in super::super) fn fail_slices(&mut self, steps: usize) {
        self.wide.fails = Some(steps);
    }

    /// Forget the wide pass that stands between two of its steps, where it has rows of the seat.
    pub(super) fn leave_slices(&mut self, seat: usize) {
        self.wide.stopped.take_if(|pass| pass.run[0] == seat);
    }

    /// Whether a wide pass that opens now ends its first step within `left`.
    pub(in super::super) fn slices_open_within(&self, rows: SeatRows<'_>, left: Duration) -> bool {
        let rows = rows.tokens.len().min(self.block_rows());
        self.wide.paces.of(0, rows).is_some_and(|took| took <= left)
    }

    /// Run consecutive prompt rows of a seat as one pass of several slices ([`slices`]): to the end without `until`, else one
    /// step at least and then as many as end before it. `false` where the pass stands between two of them. Decode passes and
    /// prompt blocks of other seats may follow, and the same rows go on from there, with the bits of a pass that never stood.
    /// While a prompt block of another seat stands between two operators, the wide pass does nothing: both would need the
    /// same room.
    ///
    /// With `scores` the last row leaves those that [`Self::pass_end`] has. What [`Leaves`] names of a slice's rows stays before
    /// the next slice writes over them.
    ///
    /// # Errors
    /// Rows that [`Self::accepts`] refuses, no two slices or more than a pass has, or others than those that stand, before any
    /// effect. A later failure fails every seat.
    pub(in super::super) fn walk_slices(
        &mut self,
        rows: SeatRows<'_>,
        scores: bool,
        Leaves { left, read, keeps }: Leaves<'_>,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let start = self.position(rows.seat);
        let cuts = slices(start..start + rows.tokens.len(), self.block_rows());
        let several = (2..=self.most_slices()).contains(&cuts.len());
        let run = [rows.seat, start, rows.tokens.len()];
        let same = self.wide.stopped.as_ref().is_none_or(|own| own.run == run);
        let kept = keeps.is_none_or(|(before, _)| (1..=rows.tokens.len()).contains(&before));
        if !several || !same || !kept || !self.accepts(&[rows]) {
            return Err(invalid());
        }
        if self.stops.is_open() {
            return Ok(false);
        }
        let keeps = keeps.and_then(|(before, copy)| {
            let slice = cuts.iter().position(|cut| start + before <= cut.end)?;
            let rows = start + before - cuts[slice].start;
            Some((slice, StateKept { run: 0, rows, copy }))
        });
        // behind the last row of a slice the seat has it behind each of its layers
        let inside = keeps.filter(|(slice, kept)| kept.rows < cuts[*slice].len());
        let ended = self.guarded(|session| {
            let place = |cut: &Range<usize>| {
                vec![SeatRun {
                    seat: rows.seat,
                    first: cut.start,
                    rows: cut.len(),
                }]
            };
            let widest = cuts.iter().map(|cut| cut.len()).max().unwrap_or(0);
            let order = session.prompt_order(NanoTurn::Block(widest));
            let runs: Vec<_> = cuts.iter().map(place).collect();
            session.open_slices((&runs, inside.as_slice()), order, 0)?;
            let rows = Rows {
                run: rows,
                cuts: &cuts,
                scores,
                left,
                read,
                keeps,
            };
            session.walk_steps(&rows, run, until)
        })?;
        if ended {
            self.standing[rows.seat].position += rows.tokens.len();
        }
        Ok(ended)
    }

    fn walk_steps(
        &mut self,
        rows: &Rows<'_>,
        run: [usize; 3],
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let all = rows.run.tokens.len();
        let operators = self.ops.operators();
        let mut walk = match self.wide.stopped.take() {
            Some(stopped) => {
                if stopped.faults.iter().any(|&byte| byte != 0) {
                    let words = self.sparse.faults(all)?;
                    let words = words.view(0, stopped.faults.len())?;
                    self.uploads.put(&words, &stopped.faults)?;
                }
                stopped.walk
            }
            None => Walk {
                ran: 0,
                joined: None,
                reads: 0,
                slices: 0,
                aside: rows.cuts.iter().map(|_| None).collect(),
                picks: SlicePicks::default(),
            },
        };
        let mut clock = until.map(|until| Clock {
            until,
            ended: Instant::now(),
            running: VecDeque::new(),
        });
        if clock.is_some() {
            self.mark(0)?;
        }
        let mut steps = 0;
        let ended = loop {
            let rest = &operators[walk.ran..];
            let waits = |&(id, feeds): &(usize, bool)| feeds && self.ops.joins(id);
            let own = rest.iter().position(waits).unwrap_or(rest.len());
            let next = rest.get(own).map(|operator| operator.0);
            let cut = rows.cuts.get(walk.slices);
            if cut.is_none() && next.is_none() {
                break true;
            }
            let step = match cut {
                Some(cut) => (walk.reads * STEPS + walk.slices, cut.len()),
                None => (walk.reads * STEPS + MOST_SLICES, all),
            };
            if let Some(clock) = &mut clock {
                while let Some(mark) = clock.awaited(&self.wide.paces, step) {
                    let took = self.waited(mark)?;
                    clock.ends(&mut self.wide.paces, took);
                }
                if steps > 0 && !clock.holds(&self.wide.paces, step) {
                    break false;
                }
            }
            #[cfg(test)]
            if self.wide.fails.take_if(|behind| *behind == steps).is_some() {
                return Err("a step that fails".into());
            }
            match (cut, next) {
                (Some(_), _) => self.walk_slice(rows, &mut walk, &rest[..own], next)?,
                (None, Some(id)) => {
                    let widths: Vec<_> = rows.cuts.iter().map(Range::len).collect();
                    self.ops.join_experts(id, &widths, &walk.picks)?;
                    walk.picks = SlicePicks::default();
                    walk.ran += own + 1;
                    (walk.joined, walk.slices) = (Some(id), 0);
                    walk.reads += 1;
                }
                (None, None) => {}
            }
            steps += 1;
            if let Some(clock) = &mut clock {
                self.mark(steps)?;
                clock.running.push_back((step, steps));
            }
        };
        if let Some(mut clock) = clock {
            while let Some(&(_, mark)) = clock.running.front() {
                let took = self.waited(mark)?;
                clock.ends(&mut self.wide.paces, took);
            }
            self.card().synchronize()?;
        }
        if !ended {
            let words = self.sparse.faults(all)?;
            let mut faults = vec![0; words.len()];
            words.read(&mut faults)?;
            self.wide.stopped = Some(Stopped { run, walk, faults });
        }
        Ok(ended)
    }

    /// Run the next slice from the experts that it waits for, or the start of the pass, over `own` operators to the picks of the
    /// layer `next`, or to the end.
    fn walk_slice(
        &mut self,
        rows: &Rows<'_>,
        walk: &mut Walk,
        own: &[(usize, bool)],
        next: Option<usize>,
    ) -> Result<(), EngineError> {
        let slice = walk.slices;
        let cut = &rows.cuts[slice];
        let first = cut.start - rows.cuts[0].start;
        let tokens = &rows.run.tokens[first..][..cut.len()];
        self.on_slice(slice, slice)?;
        match walk.aside[slice].take() {
            Some(aside) => self.ops.take_up(aside)?,
            None => self.ops.open_rows(tokens, &mut self.uploads)?,
        }
        if let Some(id) = walk.joined {
            self.ops
                .advance((id, true), |ops| ops.end_feed_forward(id, cut.len()))?;
        }
        let seat = rows.run.seat;
        let keeps = rows.keeps.filter(|(own, _)| *own == slice);
        let keeps = keeps.map(|(_, kept)| (kept.rows < cut.len(), (seat, kept.copy)));
        let inside = keeps.filter(|(inside, _)| *inside).map(|(_, own)| own);
        for &(id, feeds) in own {
            self.prompt_operator((id, feeds), cut.len(), inside.as_slice())?;
            let recurs = !feeds && branches(id).is_some_and(|(sparse, _)| !sparse);
            if let Some((false, (seat, copy))) = keeps
                && recurs
            {
                self.seats.keep(seat, copy, Some(id))?;
            }
        }
        walk.slices += 1;
        if let Some(id) = next {
            self.ops
                .begin_feed_forward(id, cut.len(), &mut walk.picks)?;
            walk.aside[slice] = Some(self.ops.put_aside()?);
            return Ok(());
        }
        let scored = rows.scores && walk.slices == rows.cuts.len();
        let run = SeatRows { tokens, ..rows.run };
        self.close_slice(&[run], if scored { &[0] } else { &[] })?;
        let inside = rows.left.iter().filter_map(|&(row, to)| {
            let row = row.checked_sub(first)?;
            (row < cut.len()).then_some((row, to))
        });
        let inside: Vec<_> = inside.collect();
        let pass = NanoTurn::Block(cut.len());
        self.leave_readouts(pass, &inside)?;
        let Some(read) = rows.read else {
            return Ok(());
        };
        let before = first.checked_sub(1).map_or(read, |row| {
            let left = rows.left.iter().find(|(own, _)| *own == row);
            left.map_or(0, |(_, at)| *at)
        });
        let read = PromptRead {
            seat,
            first: cut.start,
            row: 0,
            tokens,
            before,
        };
        self.head_reads(pass, &[read])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano_attention::PICKS;

    /// The slices have every row once, none is wider than a block and none lies on both sides of the first selection. A
    /// pass that starts where another ended is cut as one pass over both.
    #[test]
    fn slices_are_the_blocks_of_any_cut() {
        for (start, end) in [
            (0, 8300),
            (0, 2048),
            (1000, 9000),
            (2047, 2050),
            (6144, 6145),
        ] {
            let whole = slices(start..end, 2048);
            assert!(whole.iter().cloned().flatten().eq(start..end));
            let narrow = |cut: &Range<usize>| cut.len() <= 2048;
            assert!(whole.iter().all(narrow));
            assert!(
                whole
                    .iter()
                    .all(|cut| cut.end <= PICKS || cut.start >= PICKS)
            );
            for passes in 1..=4 {
                let again = whole
                    .chunks(passes)
                    .flat_map(|pass| slices(pass[0].start..pass[pass.len() - 1].end, 2048));
                assert!(again.eq(whole.iter().cloned()));
            }
        }
        assert!(slices(7..7, 2048).is_empty());
    }
}
