// =============================================================================
// File: nano_verify.rs
// Description: Rows of Nano seats that may be taken back: the tokens that a drafter proposed run as decode rows of their seats,
//              and the seats keep as many of them as the driver says.
// Example: let picks = span.verify(&[SpanRun { seat, position, tokens: &[last, first, second] }])?; span.keep(&[(seat, 2)])?;
// =============================================================================

//! The rows of a run are the decode rows of one seat, and they have the bits of steps one by one. Their keys go into the cache
//! at their positions, where the rows of a later pass write over those that were taken back. Their recurrent states move only
//! with [`NanoSpan::keep`], on every stage at once and behind the call, so the next pass of a stage stands behind it by itself.

use super::{
    EngineError, GROUP_ROWS, Group, Instant, Kept, Life, MODEL, NanoSpan, Owner, Round, RowToken,
    UNSURE_ROWS, held, invalid, most_groups,
};
use crate::nano_arena::operators::session::KeptRows;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// The calls whose rows may wait for their answers at once, and the most rows of one.
const CALLS: usize = 2;
pub(crate) const CALL_ROWS: usize = UNSURE_ROWS / CALLS;

/// Consecutive tokens of a seat at its next positions, which may be taken back from any of them on.
#[derive(Clone, Copy, Debug)]
pub struct SpanRun<'a> {
    pub seat: usize,
    pub position: usize,
    pub tokens: &'a [u32],
}

/// A run that waits for its answer.
#[derive(Clone, Copy)]
struct Try {
    life: Life,
    position: usize,
    rows: usize,
    /// Where the inputs of its pass wait, and the rows of that pass.
    pass: (usize, usize),
    /// Its first row in the pass.
    first: usize,
}

/// The calls that wait. The inputs of call `i` lie from row `i * CALL_ROWS` of the room on.
#[derive(Default)]
pub(super) struct Tries([Vec<Try>; CALLS]);

impl Tries {
    pub(super) fn seats(&self) -> impl Iterator<Item = usize> {
        self.0.iter().flatten().map(|run| run.life.seat)
    }

    pub(super) fn wait(&self, seat: usize) -> bool {
        self.seats().any(|other| other == seat)
    }

    /// The seat starts again, so nobody asks for its rows.
    pub(super) fn forget(&mut self, seat: usize) {
        for call in &mut self.0 {
            call.retain(|run| run.life.seat != seat);
        }
    }

    fn free(&self) -> Option<usize> {
        self.0.iter().position(Vec::is_empty)
    }
}

/// Deal runs of these rows into groups that a pass holds: `count` of them, or more where they do not fit.
fn dealt(runs: &[usize], count: usize) -> Vec<Vec<usize>> {
    let mut groups = vec![(0, Vec::new()); count.max(1)];
    for (run, &rows) in runs.iter().enumerate() {
        let least = groups.iter_mut().min_by_key(|(held, _)| *held);
        match least.filter(|(held, _)| held + rows <= GROUP_ROWS) {
            Some((held, group)) => {
                *held += rows;
                group.push(run);
            }
            None => groups.push((rows, vec![run])),
        }
    }
    let groups = groups.into_iter().map(|(_, group)| group);
    groups.filter(|group| !group.is_empty()).collect()
}

impl NanoSpan {
    /// Nobody asks for the run of the seat any more, which stands where it stood before it.
    pub(crate) fn drop_run(&mut self, seat: usize) {
        self.tries.forget(seat);
    }

    /// Make the room for rows that may be taken back on every stage, or give it back.
    ///
    /// # Errors
    /// The failure of a stage.
    pub(crate) fn tries(&mut self, on: bool) -> Result<(), EngineError> {
        self.ask(move |session| session.tries(on)).map(|_| ())
    }

    /// Whether another call may wait beside those that do.
    #[must_use]
    pub fn takes_another(&self) -> bool {
        self.tries.free().is_some()
    }

    /// The seats of a call, before any work.
    fn admit_runs(&self, runs: &[SpanRun<'_>]) -> Result<Vec<Life>, EngineError> {
        self.queues.standing()?;
        let live = self.rounds.iter().flatten().filter(|round| round.is_live());
        let busy: Vec<_> = live
            .flat_map(|round| &round.rows)
            .map(|owner| owner.life.seat)
            .collect();
        let rows = runs.iter().map(|run| run.tokens.len()).sum::<usize>();
        if !(1..=CALL_ROWS).contains(&rows) {
            return Err(invalid());
        }
        let run = |(index, run): (usize, &SpanRun<'_>)| {
            let life = self.life(run.seat)?;
            let end = run.position + run.tokens.len();
            let known = |token: &u32| (*token as usize) < MODEL.vocabulary;
            let twice = runs[..index].iter().any(|other| other.seat == run.seat);
            if (1..=GROUP_ROWS).contains(&run.tokens.len())
                && run.tokens.iter().all(known)
                && !twice
                && !busy.contains(&run.seat)
                && !self.reads(run.seat)
                && !self.tries.wait(run.seat)
                && run.position == self.position(run.seat)
                && end <= self.window
            {
                Ok(life)
            } else {
                Err(invalid())
            }
        };
        runs.iter().enumerate().map(run).collect()
    }

    /// Run the rows of some seats, a run each, wait for them and answer their greedy picks in the order of the rows. Their
    /// scores stand until the next round or prompt. The seats stand where they stood until [`Self::keep`] names what stays of
    /// each run. A row without a number, and those of its run behind it, answer no token.
    ///
    /// # Errors
    /// Runs that their seats do not take next, or as many calls that wait as may, before any work. A later failure ends the
    /// span.
    pub fn verify(&mut self, runs: &[SpanRun<'_>]) -> Result<Vec<[u32; 4]>, EngineError> {
        let call = self.tries.free().ok_or_else(invalid)?;
        let lives = self.admit_runs(runs)?;
        let seats: Vec<_> = runs.iter().map(|run| run.seat).collect();
        self.end_prompts(&seats)?;
        let base = call * CALL_ROWS;
        held(&self.shared()?.known.lost)[base..base + CALL_ROWS].fill(false);
        let rows: Vec<_> = runs.iter().map(|run| run.tokens.len()).collect();
        let total = rows.iter().sum::<usize>();
        let keep = self.late.keeps(total);
        let stages = self.queues.len();
        let over = (stages, most_groups(stages));
        let count = self.times.groups((total, GROUP_ROWS), over, None);
        let starts: Vec<_> = rows
            .iter()
            .scan(0, |end, rows| {
                *end += rows;
                Some(*end - rows)
            })
            .collect();
        let (mut places, mut group_of) = (vec![0; total], vec![0; total]);
        let mut owners: Vec<Owner> = Vec::with_capacity(total);
        for (run, &life) in runs.iter().zip(&lives) {
            owners.extend(run.tokens.iter().map(|_| Owner::from(life)));
        }
        let (mut groups, mut tries) = (Vec::new(), Vec::with_capacity(runs.len()));
        let (now, mut place) = (Instant::now(), 0);
        for (index, members) in dealt(&rows, count).iter().enumerate() {
            let width = members.iter().map(|&run| rows[run]).sum::<usize>();
            let at = base + place;
            let (mut own, mut left) = (Vec::with_capacity(width), Vec::new());
            for &run in members {
                let first = own.len();
                let readouts = self.drafts.left(runs[run].seat, rows[run]).into_iter();
                left.extend(readouts.map(|(row, readout)| (first + row, readout)));
                for (row, &token) in runs[run].tokens.iter().enumerate() {
                    let index_of = starts[run] + row;
                    let owner = Owner {
                        life: lives[run],
                        tried: Some([at + own.len(), at + first]),
                    };
                    (places[index_of], group_of[index_of]) = (place + own.len(), index);
                    owners[index_of] = owner;
                    own.push((owner, RowToken::Id(token)));
                }
                tries.push(Try {
                    life: lives[run],
                    position: runs[run].position,
                    rows: rows[run],
                    pass: (at, width),
                    first,
                });
            }
            groups.push(Arc::new(Group {
                rows: own,
                tried: Some(at),
                left,
                draws: Vec::new(),
                place,
                round: 0,
                group: index,
                after: Vec::new(),
                keep,
                timed: false,
                of: (count, None),
                due: (0..stages)
                    .map(|stage| now + self.times.ahead(stage, width))
                    .collect(),
            }));
            place += width;
        }
        let numbers: Vec<_> = (self.groups..self.groups + groups.len()).collect();
        self.groups += groups.len();
        let mut last = None;
        for (group, &number) in groups.iter().zip(&numbers) {
            for stage in 0..stages {
                let group = Arc::clone(group);
                let job = move |stage: &mut super::Stage| stage.group(&group, number);
                last = Some([self.queues.push(stage, job)?]);
            }
        }
        self.tries.0[call] = tries;
        self.kept = Kept {
            rows: owners.clone(),
            places: places.clone(),
        };
        self.rounds[0] = Some(Round {
            rows: owners,
            places,
            group_of,
            numbers,
            last: last.ok_or_else(invalid)?,
            drawn: Vec::new(),
            collected: AtomicBool::new(false),
        });
        self.collect(0)
    }

    /// Keep the first rows of the runs of some seats, as many as each names, and take the others back. It returns before a
    /// card is done.
    ///
    /// # Errors
    /// A seat without such a run, or more rows than it has, before any work. A later failure ends the span.
    pub fn keep(&mut self, keeps: &[(usize, usize)]) -> Result<(), EngineError> {
        let mut found = Vec::with_capacity(keeps.len());
        for (index, &(seat, kept)) in keeps.iter().enumerate() {
            let mut runs = self.tries.0.iter().flatten();
            let run = runs.find(|run| run.life.seat == seat && kept <= run.rows);
            let twice = keeps[..index].iter().any(|other| other.0 == seat);
            found.push((*run.filter(|_| !twice).ok_or_else(invalid)?, kept));
        }
        let mut passes: BTreeMap<(usize, usize), Vec<KeptRows>> = BTreeMap::new();
        for (run, kept) in found {
            let first = run.pass.0 + run.first;
            let known = &self.shared()?.known;
            let lost = held(&known.lost)[first..first + kept].contains(&true);
            {
                let mut seats = self.seats()?;
                let seat = &mut seats[run.life.seat];
                seat.position = run.position + kept;
                seat.sick |= lost;
            }
            passes.entry(run.pass).or_default().push(KeptRows {
                seat: run.life.seat,
                first: run.first,
                kept,
                position: run.position + kept,
            });
            self.tries.forget(run.life.seat);
        }
        for (pass, kept) in passes {
            self.queues
                .push_all(move |stage| stage.card.session.keep_rows(pass, &kept))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seats_rows_share_a_pass() {
        assert_eq!(dealt(&[4, 1, 3], 1), [vec![0, 1, 2]]);
        assert_eq!(dealt(&[4, 1, 3], 2), [vec![0], vec![1, 2]]);
        // a call of the most rows never needs more groups than a round may have
        for rows in 1..=GROUP_ROWS {
            for count in 1..=super::super::GROUP_SLOTS {
                let runs = vec![rows; CALL_ROWS / rows];
                let groups = dealt(&runs, count);
                assert!(groups.len() <= super::super::GROUP_SLOTS, "{rows} {count}");
                let mut named: Vec<_> = groups.concat();
                named.sort_unstable();
                assert_eq!(named, (0..runs.len()).collect::<Vec<_>>());
                for group in groups {
                    assert!(group.len() * rows <= GROUP_ROWS);
                }
            }
        }
    }
}
