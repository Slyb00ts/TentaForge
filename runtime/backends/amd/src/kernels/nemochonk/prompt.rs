// =============================================================================
// File: prompt.rs
// Description: The prompts of a NemoChonk target's seats: which rows go into one block, and a call that stops behind a layer and goes on later.
// Example: let rows = loop { if let Some(rows) = target.prompt(&[SeatPrompt { seat, tokens, last, left: None }], time)? { break rows } };
// =============================================================================

//! **One call** takes the next tokens of several seats. On the matrix units they share blocks of up to 2,048 rows and [`BLOCK_RUNS`]
//! seats. A lone prompt is cut at the block's multiples, so that a long one runs in whole blocks. No row's bits
//! follow from what it shares a block with.
//!
//! **A call may stop.** Told how much time is left, it ends behind the last layer that fits and answers nothing. The same
//! call again goes on from there. Until its last layer has run nothing has happened to a seat: one that had a state walks
//! a copy of it, one that had none starts over from zeros. Any other word for one of its seats drops the call.
//!
//! **A row that is no number** ends its own seat: that and every later row of the seat is answered by none until the seat
//! is emptied.

use super::block::{BLOCK_RUNS, LONE_ROWS, UNIT_ROWS};
use super::drafts::{LeftRows, PassRow, Readout};
use super::host::Team;
use super::lead::{BlockRun, FirstRows, Units};
use super::plan;
use super::round::{NextToken, StepAnswer, StepAsk, StepToken};
use super::seats::RecordCopy;
use super::target::{NemochonkTarget, PairCards};
use super::{STREAM_WORDS, refused};
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_schedule::nemochonk::prompt_cuts;

/// The next tokens of a seat's prompt.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeatPrompt<'a> {
    pub(crate) seat: usize,
    pub(crate) tokens: &'a [u32],
    /// Whether the last token's vocabulary row is asked for.
    pub(crate) last: bool,
    /// Where the normed hidden rows of the last tokens go that the prediction head reads.
    pub(crate) left: Option<LeftRows>,
    /// The normed hidden row of the position before the first token, which the prediction head reads beside it. None where
    /// nobody knows it, and at the first position.
    pub(crate) before: Option<&'a Readout>,
    /// A position of the seat inside these tokens or behind the last one whose state is kept for a handle, if there is room.
    pub(crate) kept: Option<usize>,
}

/// A row of the vocabulary for each run or row that asked for one and met no value that is no number.
pub(crate) type VocabularyRows = Vec<Option<Vec<f32>>>;

/// FP16 rows of the stream's width that a seat's prompt takes from position `first` on in place of its tokens' embeddings:
/// a vision tower's.
#[derive(Debug)]
pub(super) struct PlacedRows {
    pub(super) seat: usize,
    pub(super) first: usize,
    pub(super) rows: Vec<u16>,
}

/// An FP16 value in binary32, exactly. Without a branch, so that a loop over a row runs in vectors.
const fn widened(bits: u16) -> f32 {
    // the exponent's bias differs by 112, which a product carries over for the values below the smallest normal one too
    let bias = f32::from_bits(0x7780_0000);
    let magnitude = f32::from_bits(((bits & 0x7fff) as u32) << 13) * bias;
    let beyond = if bits & 0x7c00 == 0x7c00 {
        0x7f80_0000
    } else {
        0
    };
    f32::from_bits(magnitude.to_bits() | beyond | ((bits & 0x8000) as u32) << 16)
}

/// Whether placed rows lie over any of these positions of seats.
pub(super) fn overlaid(placed: &[PlacedRows], parts: &[(usize, Range<usize>)]) -> bool {
    parts.iter().any(|(seat, positions)| {
        let over = |own: &PlacedRows| {
            let end = own.first + own.rows.len() / STREAM_WORDS;
            own.seat == *seat && own.first < positions.end && positions.start < end
        };
        placed.iter().any(over)
    })
}

/// Writes the placed rows over the embeddings of a block, `rows`, whose `parts` are seats and positions one behind another.
pub(super) fn overlay(placed: &[PlacedRows], parts: &[(usize, Range<usize>)], rows: &mut [f32]) {
    let mut at = 0;
    for (seat, positions) in parts {
        for own in placed.iter().filter(|own| own.seat == *seat) {
            let end = own.first + own.rows.len() / STREAM_WORDS;
            let shared = positions.start.max(own.first)..positions.end.min(end);
            if shared.is_empty() {
                continue;
            }
            let from = &own.rows[(shared.start - own.first) * STREAM_WORDS..];
            let to = &mut rows[(at + shared.start - positions.start) * STREAM_WORDS..];
            let to = &mut to[..shared.len() * STREAM_WORDS];
            for (to, &from) in to.iter_mut().zip(from) {
                *to = widened(from);
            }
        }
        at += positions.len();
    }
}

/// A run of a call under way.
#[derive(Debug)]
struct Asked {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    last: bool,
    left: Option<LeftRows>,
    before: Option<Readout>,
    kept: Option<usize>,
    /// The last hidden row, once its block has ended, or the vocabulary row of the last token that was stepped.
    hidden: Option<Vec<f32>>,
    row: Option<Vec<f32>>,
    dead: bool,
}

/// A call that has not ended.
#[derive(Debug)]
pub(super) struct PromptCall {
    runs: Vec<Asked>,
    /// The rows of each block, and the run each part is of.
    blocks: Vec<Vec<(usize, BlockRun)>>,
    /// The first block that has not ended, and whether some of its layers have run.
    next: usize,
    begun: bool,
}

impl Asked {
    /// The rows of a part of the run that are left for the prediction head: the first of them in the part, and where they go.
    fn left_of(&self, part: &BlockRun) -> Option<(usize, LeftRows)> {
        let first = part.first - self.first;
        let left = self.left?;
        left.within(first..first + part.rows, self.tokens.len())
    }
}

impl PromptCall {
    /// Whether it is the call of these runs.
    fn is_of(&self, runs: &[SeatPrompt<'_>]) -> bool {
        let same = |(held, run): (&Asked, &SeatPrompt<'_>)| {
            (held.seat, held.last, held.left) == (run.seat, run.last, run.left)
                && held.tokens == run.tokens
        };
        self.runs.len() == runs.len() && self.runs.iter().zip(runs).all(same)
    }

    /// Whether somebody asked for a vocabulary row behind the call.
    fn answers(&self) -> bool {
        self.runs.iter().any(|run| run.last)
    }

    /// Where the call leaves a seat of its, once it ends.
    pub(super) fn end_of(&self, seat: usize) -> Option<usize> {
        let run = self.runs.iter().find(|run| run.seat == seat);
        run.map(|run| run.first + run.tokens.len())
    }
}

/// The parts of each block of these runs, of up to `most` rows: a lone run cut at the multiples of a block, several behind
/// each other as far as they fit.
fn blocks_of(runs: &[Asked], most: usize) -> io::Result<Vec<Vec<(usize, BlockRun)>>> {
    let part = |of: usize, first: usize, rows: usize| {
        let Asked { seat, kept, .. } = runs[of];
        let kept = kept.and_then(|kept| kept.checked_sub(first));
        let kept = kept.filter(|kept| (1..=rows).contains(kept));
        let run = BlockRun {
            seat,
            first,
            rows,
            kept,
        };
        (of, run)
    };
    if let [run] = runs {
        // Wide blocks start where the run does: a call has the rows of one.
        let base = if most > UNIT_ROWS { run.first } else { 0 };
        let first = run.first - base;
        let cuts = prompt_cuts(first..first + run.tokens.len(), most);
        let cuts = cuts.ok_or_else(|| refused("a prompt of no tokens"))?;
        return Ok(cuts
            .map(|cut| vec![part(0, base + cut.start, cut.len())])
            .collect());
    }
    let mut blocks = vec![Vec::new()];
    let mut room = most;
    for (of, run) in runs.iter().enumerate() {
        let mut first = run.first;
        let end = first + run.tokens.len();
        while first < end {
            if room == 0 || blocks.last().is_some_and(|parts| parts.len() == BLOCK_RUNS) {
                blocks.push(Vec::new());
                room = most;
            }
            let rows = room.min(end - first);
            if let Some(parts) = blocks.last_mut() {
                parts.push(part(of, first, rows));
            }
            (first, room) = (first + rows, room - rows);
        }
    }
    Ok(blocks)
}

impl PairCards {
    /// Copies records on the cards that have them. The cards are idle.
    pub(super) fn copy(&mut self, copies: &[Vec<Option<RecordCopy>>]) -> io::Result<()> {
        let mut plans = Vec::new();
        for rank in 0..self.cards() {
            let copies = copies
                .iter()
                .filter_map(|cards| cards.get(rank).copied().flatten());
            let plan =
                copies.map(|(to, from, bytes)| plan::copied_quads(to, from, bytes.div_ceil(16)));
            let plan = plan.collect::<io::Result<Vec<_>>>()?;
            if !plan.is_empty() {
                plans.push((rank, plan));
            }
        }
        self.launch(&plans)
    }
}

impl NemochonkTarget {
    /// Consumes the next tokens of several different seats. `left` is how long the call may take before it has to stop, or
    /// none for one that runs to its end. The answer is none where it stopped: no seat has moved, and the same call goes
    /// on. Otherwise it is each run's last vocabulary row, none where nobody asked or its seat met a value that is no
    /// number ([`Self::ended`]). A seat's bits do not follow from the cut or from the others.
    ///
    /// # Errors
    ///
    /// No runs, a run of no tokens or of more than its seat or the pool has room for, a token outside the vocabulary, a seat
    /// named twice, or more seats that hold tokens than there are copies for in a call that may stop: refused before anything
    /// is submitted, and every seat goes on. Any later error leaves the layers at different positions, so the target answers
    /// nothing afterwards and has to be loaded again.
    pub(crate) fn prompt(
        &mut self,
        runs: &[SeatPrompt<'_>],
        left: Option<Duration>,
    ) -> io::Result<Option<VocabularyRows>> {
        self.prompt_of(runs, left, self.most_rows())
    }

    /// [`Self::prompt`] in blocks of at most `most` rows, which a test cuts smaller.
    pub(super) fn prompt_of(
        &mut self,
        runs: &[SeatPrompt<'_>],
        left: Option<Duration>,
        most: usize,
    ) -> io::Result<Option<VocabularyRows>> {
        if self.under_way() > 0 || self.tries_wait(|_| false) {
            return Err(refused(
                "a prompt beside a step that is under way or rows that wait for their commit",
            ));
        }
        // The rows that stay of a verify lie where a block writes, until the cards have taken them.
        self.takes_rows()?;
        let end = left.map(|left| Instant::now() + left);
        let mut pass = match self.stopped.take() {
            Some(pass) if pass.is_of(runs) => pass,
            held => {
                self.stopped = held;
                self.planned(runs, left.is_some(), most)?
            }
        };
        self.rest();
        // A worker can unwind after a state write. Only a completed pass may reopen the seats.
        self.failed = true;
        let whole = if self.units.is_some() {
            self.walk(&mut pass, end)?
        } else {
            self.led(&mut pass)?;
            true
        };
        self.failed = false;
        if !whole {
            self.stopped = Some(pass);
            return Ok(None);
        }
        let ended = Instant::now();
        let answers = pass.answers();
        let rows = self.landed(pass)?;
        if let Some(units) = self.units.as_mut().filter(|_| answers) {
            units.answered(ended.elapsed());
        }
        Ok(Some(rows))
    }

    /// Drops the stopped call if a seat is one of its. Its seats are where they were before it.
    pub(crate) fn lapse(&mut self, seat: usize) {
        let held = self.stopped.as_ref();
        if held.is_some_and(|pass| pass.runs.iter().any(|run| run.seat == seat)) {
            self.drop_stopped();
        }
    }

    fn drop_stopped(&mut self) {
        for run in self.stopped.take().into_iter().flat_map(|pass| pass.runs) {
            self.seats.lapse(run.seat);
            self.seats.unsees(run.seat, run.first);
            if run.kept.is_some() {
                self.seats.forget_kept(run.seat);
            }
        }
        if let Some(units) = &mut self.units {
            units.lapse();
        }
    }

    /// A new call, with the records its seats walk in place. A call that had stopped is dropped.
    fn planned(
        &mut self,
        runs: &[SeatPrompt<'_>],
        stops: bool,
        most: usize,
    ) -> io::Result<PromptCall> {
        if runs.is_empty() || !(1..=self.most_rows()).contains(&most) {
            return Err(refused(
                "a prompt of no seat, or a block of no or too many rows",
            ));
        }
        for (i, run) in runs.iter().enumerate() {
            self.admit(run.seat, run.tokens)?;
            if runs[..i].iter().any(|before| before.seat == run.seat) {
                return Err(refused("a prompt names one seat twice"));
            }
        }
        for run in runs {
            let end = self.position(run.seat) + run.tokens.len();
            self.hold(run.seat, end)?;
        }
        self.drop_stopped();
        // A lone prompt nobody waits beside runs in wide blocks, where there is memory for them.
        let long = matches!(runs, [run] if run.tokens.len() > UNIT_ROWS);
        let most = if long && !stops && most == UNIT_ROWS && self.widens()? {
            LONE_ROWS
        } else {
            most
        };
        let asked = runs.iter().map(|run| Asked {
            seat: run.seat,
            first: self.position(run.seat),
            tokens: run.tokens.to_vec(),
            last: run.last,
            left: run.left,
            before: run.before.cloned(),
            kept: None,
            hidden: None,
            row: None,
            dead: self.ended(run.seat),
        });
        let mut asked = asked.collect::<Vec<_>>();
        if self.units.is_some() {
            for (own, run) in asked.iter_mut().zip(runs) {
                let within = own.first + 1..=own.first + own.tokens.len();
                let kept = run.kept.filter(|kept| !own.dead && within.contains(kept));
                if kept.is_some() && self.seats.keep_next(own.seat)? {
                    own.kept = kept;
                }
            }
        }
        let mut copies = Vec::new();
        for run in asked.iter().filter(|run| !run.dead) {
            if run.first == 0 {
                copies.push(self.seats.started(run.seat)?);
            } else if stops && self.units.is_some() {
                match self.seats.walk(run.seat) {
                    Ok(copy) => copies.push(copy),
                    Err(error) => {
                        for run in &asked {
                            self.seats.lapse(run.seat);
                            if run.kept.is_some() {
                                self.seats.forget_kept(run.seat);
                            }
                        }
                        return Err(error);
                    }
                }
            }
        }
        self.failed = true;
        self.grid.copy(&copies)?;
        self.failed = false;
        Ok(PromptCall {
            blocks: blocks_of(&asked, most)?,
            runs: asked,
            next: 0,
            begun: false,
        })
    }

    /// Runs the blocks of a call on the matrix units until its end or until the time is over, and answers whether it ended.
    fn walk(&mut self, pass: &mut PromptCall, end: Option<Instant>) -> io::Result<bool> {
        let team = Team::lease();
        let answers = pass.answers();
        let PromptCall {
            runs,
            blocks,
            next,
            begun,
        } = pass;
        let mut moved = false;
        while let Some(block) = blocks.get(*next) {
            // The seats that ended have nothing to run.
            let parts = block.iter().filter(|(of, _)| !runs[*of].dead);
            let parts = parts.copied().collect::<Vec<_>>();
            if !parts.is_empty() || *begun {
                let left = end.map(|end| end.saturating_duration_since(Instant::now()));
                if moved && left == Some(Duration::ZERO) {
                    return Ok(false);
                }
                if !*begun {
                    let tokens = parts.iter().flat_map(|(of, part)| {
                        let run = &runs[*of];
                        &run.tokens[part.first - run.first..][..part.rows]
                    });
                    let tokens = tokens.copied().collect::<Vec<_>>();
                    let mut before = 0;
                    let left = parts.iter().filter_map(|(of, part)| {
                        let start = before;
                        before += part.rows;
                        let (first, left) = runs[*of].left_of(part)?;
                        Some((start + first, left))
                    });
                    let left = left.collect::<Vec<_>>();
                    let parts = parts.iter().map(|(_, part)| *part).collect::<Vec<_>>();
                    let places = parts
                        .iter()
                        .map(|part| (part.seat, part.first..part.first + part.rows))
                        .collect::<Vec<_>>();
                    // The rows of a picture lie over the embeddings of their tokens, which the host does.
                    let given =
                        !self.units.as_ref().is_some_and(Units::embeds) || self.overlaid(&places);
                    let embeddings = given
                        .then(|| self.embedded(&team, &tokens, &places))
                        .transpose()?;
                    let first = match &embeddings {
                        Some(embeddings) => FirstRows::Given(embeddings),
                        None => FirstRows::Tokens(&tokens),
                    };
                    let units =
                        { self.units.as_mut() }.ok_or_else(|| refused("no matrix units"))?;
                    let bound = (self.layers.as_slice(), &self.tables);
                    let cards = self.grid.cards_mut();
                    units.begin(
                        cards,
                        &team,
                        bound,
                        &self.seats,
                        (&parts, &left),
                        (first, self.width),
                    )?;
                    *begun = true;
                }
                let units = { self.units.as_mut() }.ok_or_else(|| refused("no matrix units"))?;
                let bound = (self.layers.as_slice(), &self.tables);
                let left = end.map(|end| end.saturating_duration_since(Instant::now()));
                let cards = self.grid.cards_mut();
                let behind = answers && *next + 1 == blocks.len();
                if !units.go_on(cards, &team, bound, (left, behind))? {
                    return Ok(false);
                }
                for ((of, part), hidden) in parts.iter().zip(units.ended()?) {
                    let run = &mut runs[*of];
                    run.dead = hidden.is_none();
                    let last = part.first + part.rows == run.first + run.tokens.len();
                    run.hidden = hidden.filter(|_| last && run.last);
                }
                if self.head.is_some() {
                    let began = Instant::now();
                    let count = parts.iter().map(|(_, part)| part.rows).sum();
                    let normed = units.normed_rows(count, self.width);
                    let rows = self.head_rows(runs, &parts, &normed);
                    self.head_stores(&rows, normed.last().copied())?;
                    if let Some(units) = &mut self.units {
                        units.stored(count, began.elapsed());
                    }
                }
                (*begun, moved) = (false, true);
            }
            *next += 1;
        }
        Ok(true)
    }

    /// The rows of a block's `parts` for the prediction head, each beside the one before it: `normed` has the places of the
    /// block's own. A picture's rows are left out, for the head reads tokens.
    fn head_rows(
        &self,
        runs: &[Asked],
        parts: &[(usize, BlockRun)],
        normed: &[u64],
    ) -> Vec<PassRow> {
        let mut rows = Vec::with_capacity(normed.len());
        let mut start = 0;
        for (of, part) in parts {
            let run = &runs[*of];
            let own = &normed[start..start + part.rows];
            start += part.rows;
            if run.dead {
                continue;
            }
            let first = if part.first > run.first {
                self.carried()
            } else {
                run.before.as_ref().map_or(0, Readout::address)
            };
            let tokens = &run.tokens[part.first - run.first..];
            let befores = [first].into_iter().chain(own.iter().copied());
            let own = (part.first..)
                .zip(tokens.iter().zip(befores))
                .take(part.rows);
            let own = own.map(|(position, (&token, before))| PassRow {
                seat: part.seat,
                position,
                token: Ok(token),
                before,
            });
            let pictured = self.overlaid(&[(part.seat, part.first..part.first + part.rows)]);
            rows.extend(own.filter(|row| !pictured || !self.is_placed(row.seat, row.position)));
        }
        rows
    }

    /// Runs a call in the blocks the host leads, or token by token where a type has no tile program. In a block a value that is
    /// no number ends the target, except for a row that a BF16 product noted, which ends the seat.
    fn led(&mut self, pass: &mut PromptCall) -> io::Result<()> {
        let team = Team::lease();
        for (of, part) in pass.blocks.iter().flatten() {
            let run = &mut pass.runs[*of];
            let within = part.first - run.first..part.first - run.first + part.rows;
            let last = run.last && within.end == run.tokens.len();
            if run.dead {
                continue;
            }
            if self.tiled {
                let seat = (part.seat, part.first);
                let left = run.left_of(part).map(|(_, left)| left);
                let wanted = left.map_or(0, LeftRows::rows).max(usize::from(last));
                // The prediction head reads all of them.
                let wanted = if self.has_head() { part.rows } else { wanted };
                let tokens = &run.tokens[within];
                let Some(hidden) = self.block(&team, seat, tokens, wanted)? else {
                    run.dead = true;
                    continue;
                };
                if self.head.is_some() {
                    run.before =
                        self.head_stores_given(seat, tokens, &hidden, run.before.take())?;
                }
                if let (Some(left), Some(head)) = (left, &mut self.head) {
                    let rows = left.rows() * STREAM_WORDS;
                    head.write(left, &hidden[hidden.len() - rows..])?;
                }
                run.hidden = last.then(|| hidden[hidden.len() - STREAM_WORDS..].to_vec());
                continue;
            }
            for (position, &token) in (part.first..).zip(&run.tokens[within]) {
                let own = BlockRun {
                    first: position,
                    rows: 1,
                    ..*part
                };
                // The row the head reads beside the next token, and where the last one's goes.
                let place = self.readouts(1, 0).and_then(|own| own.each().pop());
                let row = NextToken {
                    seat: part.seat,
                    position,
                    token: StepToken::Given(token),
                    ask: StepAsk::Row,
                    left: place.as_ref().map(Readout::address),
                };
                run.row = self.stepped(&[row], false)?.pop().and_then(StepAnswer::row);
                run.dead = run.row.is_none();
                if run.dead {
                    break;
                }
                let before = std::mem::replace(&mut run.before, place);
                let stored = PassRow {
                    seat: part.seat,
                    position,
                    token: Ok(token),
                    before: before.as_ref().map_or(0, Readout::address),
                };
                self.head_stores(&[stored], None)?;
                if let (Some((_, left)), Some(row)) = (run.left_of(&own), &run.before) {
                    self.head_copies(left, row)?;
                }
            }
        }
        Ok(())
    }

    /// Moves the seats of a call whose layers have all run, and answers the rows it was asked for.
    fn landed(&mut self, pass: PromptCall) -> io::Result<VocabularyRows> {
        let hidden = pass.runs.iter().filter(|run| !run.dead);
        let hidden = hidden.filter_map(|run| run.hidden.as_deref());
        let hidden = hidden.collect::<Vec<_>>().concat();
        self.failed = true;
        let mut rows = Vec::with_capacity(hidden.len() / STREAM_WORDS);
        for hidden in hidden.chunks(BLOCK_RUNS * STREAM_WORDS) {
            rows.extend(self.grid.read_out(&self.readout, hidden)?);
        }
        self.failed = false;
        let mut rows = rows.into_iter();
        let mut answers = Vec::with_capacity(pass.runs.len());
        for run in pass.runs {
            let asked = !run.dead && run.hidden.is_some();
            let read = if asked { rows.next().flatten() } else { None };
            let row = read.or(run.row.filter(|_| run.last && !run.dead));
            self.seats.adopt(run.seat);
            let ended = run.dead || (asked && row.is_none());
            if run.kept.is_some() {
                self.seats.kept_whole(run.seat, run.kept.filter(|_| !ended));
            }
            self.moved(run.seat, run.first + run.tokens.len(), ended);
            answers.push(row);
        }
        Ok(answers)
    }
}

#[cfg(test)]
impl NemochonkTarget {
    /// The next tokens of one seat in one call that does not stop, and the last one's vocabulary row where it is asked for.
    pub(super) fn prompt_block(
        &mut self,
        seat: usize,
        tokens: &[u32],
        last: bool,
    ) -> io::Result<Option<Vec<f32>>> {
        self.prompt_blocks_of(seat, tokens, last, self.most_rows())
    }

    /// [`Self::prompt_block`] in blocks of at most `most` rows.
    pub(super) fn prompt_blocks_of(
        &mut self,
        seat: usize,
        tokens: &[u32],
        last: bool,
        most: usize,
    ) -> io::Result<Option<Vec<f32>>> {
        let run = SeatPrompt {
            seat,
            tokens,
            last,
            left: None,
            before: None,
            kept: None,
        };
        let rows = self.prompt_of(&[run], None, most)?;
        Ok(rows.and_then(|mut rows| rows.pop().flatten()))
    }
}

/// Every FP16 value widens to itself, and a block takes of the placed rows those of its own seats and positions.
#[test]
fn placed_rows_stand_where_their_seats_positions_do() {
    for bits in 0..=u16::MAX {
        let expected = crate::plugin::image_rows::half_to_f32(bits);
        assert_eq!(widened(bits).to_bits(), expected.to_bits(), "{bits:#06x}");
    }
    let half = crate::kernels::whisper_runner::half_bits;
    let placed = |seat, first, values: &[f32]| PlacedRows {
        seat,
        first,
        rows: values
            .iter()
            .flat_map(|&value| vec![half(value); STREAM_WORDS])
            .collect(),
    };
    let placed = [
        placed(3, 4, &[1., 2., 3.]),
        placed(5, 0, &[4.]),
        placed(3, 9, &[5.]),
    ];
    // positions 5 to 9 of seat 3, then 0 to 2 of seat 5, then 0 to 1 of a seat with nothing placed
    let parts = [(3, 5..10), (5, 0..3), (4, 0..2)];
    let mut rows = vec![-1.; 10 * STREAM_WORDS];
    overlay(&placed, &parts, &mut rows);
    let firsts = rows.iter().step_by(STREAM_WORDS).copied();
    assert_eq!(
        firsts.collect::<Vec<_>>(),
        [2., 3., -1., -1., 5., 4., -1., -1., -1., -1.]
    );
    assert!(
        rows.chunks(STREAM_WORDS)
            .all(|row| row.iter().all(|value| *value == row[0]))
    );
}

#[test]
fn a_call_packs_its_runs_into_blocks_and_cuts_a_lone_one_at_their_multiples() {
    let run = |seat, first, rows| Asked {
        seat,
        first,
        tokens: vec![0; rows],
        last: true,
        left: None,
        before: None,
        kept: None,
        hidden: None,
        row: None,
        dead: false,
    };
    let shape = |runs: &[Asked]| {
        let blocks = blocks_of(runs, 1024).unwrap();
        let parts = |block: Vec<(usize, BlockRun)>| {
            let parts = block
                .into_iter()
                .map(|(of, part)| (of, part.first, part.rows));
            parts.collect::<Vec<_>>()
        };
        blocks.into_iter().map(parts).collect::<Vec<_>>()
    };
    let lone = shape(&[run(5, 1000, 1100)]);
    assert_eq!(
        lone,
        [
            vec![(0, 1000, 24)],
            vec![(0, 1024, 1024)],
            vec![(0, 2048, 52)]
        ]
    );
    let packed = shape(&[run(3, 7, 600), run(1, 0, 600), run(2, 9, 10)]);
    let split = vec![(1, 424, 176), (2, 9, 10)];
    assert_eq!(packed, [vec![(0, 7, 600), (1, 0, 424)], split]);
    let many = (0..BLOCK_RUNS + 1)
        .map(|seat| run(seat, 0, 2))
        .collect::<Vec<_>>();
    let many = shape(&many);
    assert_eq!(
        (many.len(), many[0].len(), many[1].len()),
        (2, BLOCK_RUNS, 1)
    );
}
